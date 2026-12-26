"""The learned editor (GPU): training, and inference on any split with exactly LCR-S's gates. Plan: PLAN.md.

    python explore/training/train_editor.py train --evidence real        # exit code 3: step-250 check failed
    python explore/training/train_editor.py train --evidence none        # matched control, edit instructions hidden
    python explore/training/train_editor.py run --split cocodev0 cocodev1

Input to BLIP's own text decoder:  [DEC] draft with instruction [SEP] answer [SEP], image through the frozen
cross-attention. `( no )` / `( no , frisbee )` must be executed (answer: the new caption); `( ? )` is judged
(answer: right / wrong). Trainable: self-attention, feed-forward, LM-head transform.
`run` reads A_<split>_lcr4.json with its _capsig.json and _cons.json, like scripts/57, and writes
coco_eval_<split>_<system>.json. It fits nothing and never opens a test split.
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import editing  # noqa: E402
from lcr import cache, claims, coco, config, data, subtract  # noqa: E402
from lcr.region_evidence import partition  # noqa: E402

FROZEN = ("embeddings", "crossattention", "predictions.decoder", "predictions.bias")
P, OUT, CHECK_FAILED = config.CACHE / "pipeline", HERE / "out", 3
strip = lambda prompt: re.sub(r" \( no( , \w+)? \)", "", prompt)          # hides edit orders, keeps the question form
bare = lambda prompt: strip(prompt).replace(" ( ? )", "")


def unfreeze(decoder):
    """Parameters to train; the tied output embedding and all cross-attention stay as they were."""
    out = []
    for name, p in decoder.named_parameters():
        p.requires_grad_(not any(f in name for f in FROZEN))
        if p.requires_grad:
            out.append((name, p))
    return out


def encode(cap, examples, see, weight):
    """Token ids, attention mask and loss weights (0 on prompt and padding), aligned with the input ids.
    `see` maps the prompt to what the model reads; weights always come from the true edit, so the control
    optimises the same tokens with the same weights."""
    tok = lambda s: cap.tok(s, add_special_tokens=False)["input_ids"]
    seqs = []
    for _, prompt, target, *_ in examples:
        tgt, head = tok(target) + [cap.sep], [cap.bos, *tok(see(prompt)), cap.sep]
        w = editing.edit_weights(tok(bare(prompt)) + [cap.sep], tgt, weight)
        seqs.append((head + tgt, np.r_[np.zeros(len(head), np.float32), w]))
    n = max(len(s) for s, _ in seqs)
    ids = torch.full((len(seqs), n), cap.pad); mask = torch.zeros((len(seqs), n), dtype=torch.long); wts = torch.zeros(len(seqs), n)
    for b, (s, w) in enumerate(seqs):
        ids[b, :len(s)] = torch.tensor(s); mask[b, :len(s)] = 1; wts[b, :len(s)] = torch.from_numpy(w)
    return ids, mask, wts


def token_loss(logits, ids, wts):
    """Weighted CE, and the unweighted CE on the edit tokens alone (weight > 1), the number that matters."""
    ce = torch.nn.functional.cross_entropy(logits[:, :-1].float().transpose(1, 2), ids[:, 1:], reduction="none")
    w = wts[:, 1:]
    edit = w > 1
    return (ce * w).sum() / w.sum(), (ce * edit).sum().detach() / edit.sum().clamp_min(1)


@torch.no_grad()
def edit(cap, emb, prompt, beams=4):
    """Beam candidates for one prompt, best first. emb: (577, 768)."""
    ids = torch.tensor([[cap.bos, *cap.tok(prompt, add_special_tokens=False)["input_ids"], cap.sep]], device=emb.device)
    out = cap.model.text_decoder.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), eos_token_id=cap.sep, pad_token_id=cap.pad,
        encoder_hidden_states=emb[None], encoder_attention_mask=torch.ones((1, emb.shape[0]), dtype=torch.long, device=emb.device),
        num_beams=beams, num_return_sequences=beams, do_sample=False, max_new_tokens=45, min_new_tokens=3)
    return [" ".join(claims.words(t)) for t in cap.decode(out[:, ids.shape[1]:])]


@torch.no_grad()
def judge(cap, embs, prompts, bs=32):
    """log P(right) - log P(wrong) for `( ? )` prompts. embs(list of positions) -> (n, 577, 768)."""
    yes, no = (cap.tok(w, add_special_tokens=False)["input_ids"][0] for w in ("right", "wrong"))
    out = []
    for s in range(0, len(prompts), bs):
        part = prompts[s:s + bs]
        ids, mask, _ = encode(cap, [("", p, "right") for p in part], lambda p: p, 1.)
        at = mask.sum(1) - 3                             # ... [SEP] right [SEP]: the step that predicts the answer
        with torch.autocast(cap.dev.type, enabled=cap.dev.type == "cuda"):
            lg = cap.decoder_forward(ids.to(cap.dev), mask.to(cap.dev), embs(range(s, s + len(part)))).logits
        lg = lg[torch.arange(len(part)), at.to(cap.dev)].float()
        out += (lg[:, yes] - lg[:, no]).tolist()
    return np.array(out)


def contracted(draft, edits, candidates):
    """First candidate that does exactly what was instructed in (almost) the draft's own words, else the draft.
    Deliberately no fallback to rules or LCR-S: the race must show the editor's own failures."""
    known = set(claims.words(draft)) | {s for _, s in edits}
    return next((t for t in candidates if not editing.violations(draft, edits, t)
                 and len(set(claims.words(t)) - known) <= 2), draft)


class Batches(torch.utils.data.IterableDataset):
    """Text side of the batches, prepared in worker processes; the same seed gives both arms the same batches."""

    def __init__(self, rows, refs, table, seed, bs):
        self.args, self.bs = (rows, refs, table), bs
        self.seed = seed

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        s = editing.Sampler(*self.args, [self.seed, w.id if w else 0])
        while True:
            yield [s.draw() for _ in range(self.bs)]


def captioner():
    from lcr.captioner import Captioner
    return Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt"))


def name_of(a):
    return f"editor_{a.evidence}" + (f"_{a.tag}" if a.tag else "")


# ----------------------------------------------------------------------------------------------------------- train
def train(a):
    name = name_of(a)
    if (OUT / f"{name}.pt").exists():
        raise FileExistsError(f"{name} is trained already; use --tag")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    fit = [r for r in cache.load_json(P / "A_B_lcr4.json") if partition(r["id"]) == "fit"]
    keep = ("cls", "kind", "word", "pos", "blip_alts")
    fit = [dict(id=r["id"], draft=r["draft"], claims=[{k: c[k] for k in keep} for c in r["claims"]]) for r in fit]
    refs = {r["id"]: data.references(r["id"]) for r in fit}
    table = cache.load_json(config.RESULTS / "confusion_table.json")
    number = lambda iid: data.parse_id(iid)[1]
    held, rows = [r for r in fit if number(r["id"]) % 10 == 0], [r for r in fit if number(r["id"]) % 10]
    n_wrong = sum(c["kind"] == "thing" and c["cls"] not in claims.reference_classes(refs[r["id"]]) for r in fit for c in r["claims"])
    n_thing = sum(c["kind"] == "thing" for r in fit for c in r["claims"])
    cap = captioner()
    dec, dev = cap.model.text_decoder, cap.dev
    amp = dev.type == "cuda"
    blip = cache.open_blip("train")
    embed = lambda ids: torch.from_numpy(np.stack([np.asarray(blip[number(i)]) for i in ids])).float().to(dev)
    see = (lambda p: p) if a.evidence == "real" else strip

    hs = editing.Sampler(held, refs, table, a.seed + 1)
    held_all = [hs.draw() for _ in range(a.heldout)]
    held_edit = [e for e in held_all if e[3] not in ("untagged", "ask")]
    held_ask = [e for e in held_all if e[3] == "ask"]
    held_gen = [e for e in held_edit if e[3] != "swap"][:48]
    params = unfreeze(dec)
    opt = torch.optim.AdamW([dict(params=[p for _, p in params if p.ndim > 1], weight_decay=.01),
                             dict(params=[p for _, p in params if p.ndim < 2], weight_decay=0.)], lr=a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=.1)
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    log = dict(args={k: v for k, v in vars(a).items() if k != "split"}, trainable_params=sum(p.numel() for _, p in params),
               train_images=len(rows), heldout_images=len(held), wrong_thing_rate_B_fit=n_wrong / n_thing, curve=[], heldout=[])

    @torch.no_grad()
    def heldout():
        """Unseen B_fit images: CE on edit tokens with / without the order, exact execution, and the judge."""
        from lcr.metrics import auroc
        dec.eval(); res = {}
        for cond, f in (("tagged", see), ("stripped", strip)):
            ls = []
            for s in range(0, len(held_edit), 32):
                ex = held_edit[s:s + 32]
                ids, mask, w = encode(cap, ex, f, a.edit_weight)
                with torch.autocast(dev.type, enabled=amp):
                    lg = cap.decoder_forward(ids.to(dev), mask.to(dev), embed([e[0] for e in ex])).logits
                ls.append(float(token_loss(lg, ids.to(dev), w.to(dev))[1]))
            res[cond] = float(np.mean(ls))
        done = 0
        for iid, prompt, *_ in held_gen:
            d = bare(prompt)
            order = [(c.cls, "") for c in claims.extract(d) if f" {c.word} ( no )" in f" {prompt}"]
            done += contracted(d, order, edit(cap, embed([iid])[0], see(prompt))[:1]) != d
        res["executed_exactly"] = 100 * done / max(len(held_gen), 1)
        y = np.array([e[2] == "right" for e in held_ask])
        own = [e[0] for e in held_ask]
        for cond, imgs in (("judge_auroc", own), ("judge_auroc_other_image", own[1:] + own[:1])):
            s = judge(cap, lambda ix: embed([imgs[i] for i in ix]), [e[1] for e in held_ask])
            res[cond] = auroc(s[y], s[~y])
        dec.train()
        return res

    loader = iter(torch.utils.data.DataLoader(Batches(rows, refs, table, a.seed, a.bs), batch_size=None, num_workers=a.workers))
    dec.train(); t0, run, failed = time.time(), [], False
    for step in range(1, a.steps + 1):
        ex = next(loader)
        ids, mask, w = (x.to(dev) for x in encode(cap, ex, see, a.edit_weight))
        with torch.autocast(dev.type, enabled=amp):
            logits = cap.decoder_forward(ids, mask, embed([e[0] for e in ex])).logits
        loss, on_edit = token_loss(logits, ids, w)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for _, p in params], 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        run.append((loss.item(), on_edit.item()))
        if step % 50 == 0 or step == a.steps:
            m = np.mean(run[-50:], axis=0)
            log["curve"].append([step, *map(float, m)])
            print(f"step {step}/{a.steps} loss {m[0]:.3f} edit-token CE {m[1]:.3f} {(time.time() - t0) / 60:.2f} min", flush=True)
        if step % 250 == 0 or step == a.steps:
            h = dict(step=step, **heldout()); log["heldout"].append(h); print("held-out", h, flush=True)
            if step == 250 and a.evidence == "real" and check_fails(h):
                failed = True
                break
    log.update(train_minutes=(time.time() - t0) / 60, stopped_by_check=failed)
    cache.save_json(log, OUT / f"{name}.json")
    if failed:
        print("STEP-250 CHECK FAILED (PLAN.md): the editor does not follow instructions; stopping", flush=True)
        raise SystemExit(CHECK_FAILED)
    torch.save({k: v.detach().half().cpu() for k, v in params}, OUT / f"{name}.pt")
    print("->", OUT / f"{name}.pt")


def check_fails(h):
    """Written before any run (PLAN.md): the order must matter and at least half the deletions must be exact."""
    return not (h["tagged"] <= 0.7 * h["stripped"] and h["executed_exactly"] >= 50)


# ------------------------------------------------------------------------------------------------------- inference
def inputs(split):
    """Rows, captioner signals and sample shares, as scripts/57 reads them."""
    if split != "B_cal" and split not in ("cocodev0", "cocodev1"):
        raise ValueError(f"{split}: only the development splits are open here")
    rec = "A_B_lcr4" if split == "B_cal" else f"A_{split}_lcr4"
    side = "A_B_look4" if split == "B_cal" else rec
    rows = cache.load_json(P / f"{rec}.json")
    if split == "B_cal":
        rows = [r for r in rows if partition(r["id"]) == "cal"]
    for r in rows:                                            # the gates need little of a record; free the rest
        r["claims"] = [dict({k: c[k] for k in ("cls", "kind", "word", "pos")},
                            rec_att={k: c["rec_att"].get(k) for k in ("action", "substitute", "tau_claim", "s_image_veto")})
                       for c in r["claims"]]
    return rows, cache.load_json(P / f"{side}_capsig.json"), {i: v["sample"] for i, v in cache.load_json(P / f"{side}_cons.json").items()}


def twin(rows, sigs, bad, captions, apply):
    """LCR-S's own matched random control (lcr.subtract.random_twin), run with another operator in place of its edit."""
    changed = {r["id"] for r in rows if captions[r["id"]] != r["draft"]}
    original = subtract.edit
    subtract.edit = lambda r, claims_, _score, *_: apply(r, claims_)
    try:
        return subtract.random_twin(rows, sigs, bad, changed, np.random.default_rng(config.SEED), lambda iid: None)
    finally:
        subtract.edit = original


def orders(r, bad, replace=False):
    """Edit orders for the claims whose word is in the draft; the substitute only in the +rep variant."""
    seen = {c.cls for c in claims.extract(r["draft"])}
    out = []
    for c in bad:
        rec = c["rec_att"]
        sub = rec["substitute"] if replace and rec["action"] == "replace" and rec["substitute"] not in seen else ""
        if c["cls"] in seen:
            out.append((c["cls"], sub))
    return out


def systems_for(rows, sig, share, models, execute, verdict, prior):
    """{system: {id: caption}} and the judge's scores. execute(row, orders) -> caption; verdict([(row, claim)]) -> log-odds."""
    asked = [(r, c) for r in rows for c in r["claims"] if subtract.eligible(c, sig[r["id"]])
             and c["cls"] in {x.cls for x in claims.extract(r["draft"])}]
    score = {(r["id"], c["cls"]): float(s) for (r, c), s in zip(asked, verdict(asked))} if verdict else {}
    out = {}

    def add(name, choose, op, with_twin=True, replace=False):
        do = lambda r, bad: op(r, orders(r, bad, replace)) if orders(r, bad, replace) else r["draft"]
        bad = {r["id"]: choose(r) for r in rows}
        out[name] = {r["id"]: do(r, bad[r["id"]]) for r in rows}
        if with_twin:
            out[name + "@rand"] = {**{r["id"]: r["draft"] for r in rows}, **twin(rows, sig, bad, out[name], do)}

    gate = lambda g: lambda r: subtract.flagged(r, sig[r["id"]], share[r["id"]], models, g)
    if verdict is None:                                       # the control has no usable question of its own
        for g in ("S-bel", "S-s4"):
            add("N" + g[1:], gate(g), execute, with_twin=False)
        return out, score
    rule = lambda r, e: next((t for t in [editing.rule_edit(r["draft"], e)] if t and not editing.violations(r["draft"], e, t)), r["draft"])
    for g in subtract.GATES:
        add("E" + g[1:], gate(g), execute, with_twin=g in ("S-bel", "S-s4"))
        add("D" + g[1:], gate(g), rule, with_twin=False)
    add("E-arb+rep", gate("S-arb"), execute, with_twin=False, replace=True)
    says_wrong = lambda t: lambda r, bad: [c for c in bad if score.get((r["id"], c["cls"]), 0.) < t]
    for g in ("S-bel", "S-s4"):
        add("E" + g[1:] + "+ask", lambda r, g=g: says_wrong(0.)(r, gate(g)(r)), execute)
    shift = float(np.log(prior / (1 - prior)))                # 50/50 in training, `prior` wrong in real drafts
    add("E-ask", lambda r: says_wrong(shift)(r, r["claims"]), execute)
    return out, score


def run(a):
    coco.register()
    name = name_of(a)
    log = cache.load_json(OUT / f"{name}.json")
    cap = captioner()
    state = torch.load(OUT / f"{name}.pt", map_location="cpu")
    own = dict(cap.model.text_decoder.named_parameters())
    if set(state) != {n for n in own if not any(f in n for f in FROZEN)}:
        raise ValueError("checkpoint does not hold exactly the trained parameters")
    with torch.no_grad():
        for k, v in state.items():
            own[k].copy_(v.float())
    cap.model.text_decoder.eval()
    models = dict(cache.load_json(config.RESULTS / "retell_belief.json"), arbiter=cache.load_json(config.RESULTS / "retell_trust.json"))
    for split in a.split:
        rows, sig, share = inputs(split)
        bundle = {r["bundle_id"] for r in rows}
        if bundle != {models["bundle_id"]} or models["arbiter"]["bundle_id"] != models["bundle_id"]:
            raise ValueError(f"{split}: records and gate models come from different Check bundles")
        rows = rows[:a.limit or None]
        blip, memo, t0 = cache.open_blip(data.parse_id(rows[0]["id"])[0]), {}, time.time()
        embed = lambda ids: torch.from_numpy(np.stack([np.asarray(blip[data.parse_id(i)[1]]) for i in ids])).float().to(cap.dev)

        def execute(r, e):
            key = (r["id"], tuple(e))
            if key not in memo:
                prompt = editing.tag(r["draft"], e)
                got = edit(cap, embed([r["id"]])[0], prompt if a.evidence == "real" else strip(prompt))
                memo[key] = contracted(r["draft"], e, got)
            return memo[key]

        verdict = lambda asked: judge(cap, lambda ix: embed([asked[i][0]["id"] for i in ix]),
                                      [editing.ask(r["draft"], c["cls"]) for r, c in asked])
        made, score = systems_for(rows, sig, share, models, execute, verdict if a.evidence == "real" else None,
                                  log["wrong_thing_rate_B_fit"])
        kind = "retell_eval" if split == "B_cal" else "coco_eval"
        folder = OUT / "smoke" if a.limit else P
        folder.mkdir(parents=True, exist_ok=True)
        suffix = f"_{a.tag}" if a.tag else ""
        for s, caps in made.items():
            path = folder / f"{kind}_{split}_{s}{suffix}.json"
            if path.exists() and not a.limit:
                raise FileExistsError(path)
            cache.save_json(dict(system=s + suffix, captions=caps, bundle_id=models["bundle_id"]), path)
            print(split, s, "changed", sum(caps[r["id"]] != r["draft"] for r in rows), "of", len(rows), flush=True)
        if score:
            cache.save_json([dict(id=i, cls=c, log_odds_right=v) for (i, c), v in score.items()],
                            (folder if a.limit else OUT) / f"judge_{split}{suffix}.json")
        print(split, f"{(time.time() - t0) / 60:.2f} min, {len(memo)} edits", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("train", "run"))
    ap.add_argument("--evidence", choices=("real", "none"), default="real")
    ap.add_argument("--split", nargs="+", default=["cocodev0", "cocodev1"], choices=["B_cal", "cocodev0", "cocodev1"])
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--edit-weight", type=float, default=5.0)
    ap.add_argument("--heldout", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0, help="run: first images only; writes to out/smoke, never to the race")
    a = ap.parse_args()
    dict(train=train, run=run)[a.stage](a)


if __name__ == "__main__":
    main()
