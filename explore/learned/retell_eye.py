"""Retell trained on reliable evidence (protocol, "Sağlam kanıtla eğitilmiş Retell"): frozen captioner, one evidence token per object claim, gated blocks as in lcr/retell.py.

    python explore/learned/retell_eye.py pools --part 0 5      # GPU: drafts of train2014 -> data/cache/learned/rt_pool_<k>of<n>.json, training pairs (draft, target)
    python explore/learned/retell_eye.py see                   # GPU: the eye on the images of all pairs -> rt_see.npz
    python explore/learned/retell_eye.py train [--steps 3000]  # GPU -> data/cache/ckpt/retell_eye.pt
    python explore/learned/retell_eye.py write --split fit     # GPU: doubted claims of seeing_jobs_<split>.json -> explore/combined/out/retell_eye_<split>.json {claim: {real, none, false}}
A record: the claimed object, where the captioner looked when it wrote the word (attention-weighted image tokens), the eye's belief, the most believed other object of the same kind, and keep / remove / replace.
Targets are captions of the captioner itself, never a human sentence; the human labels of train2014 only say which of them name a wrong object.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(HERE.parent / "zoom"), str(HERE.parent / "evidence"), str(ROOT), str(ROOT / "scripts")]
import compare as C  # noqa: E402
from claim_features import SAMPLING, train_image, train_manifest  # noqa: E402
from offlist_extract import positions  # noqa: E402
from lcr import cache, chair, claims, coco, config, data, naming, retell  # noqa: E402

D, OUT, CKPT, DRAWS, SKIP = config.CACHE / "learned", HERE.parent / "combined/out", config.CACHE / "ckpt/retell_eye.pt", 50, {"orange"}
KEEP, REMOVE, REPLACE, TAG = 1, 2, 3, ""


# ---- training pairs
def target(draft, pool, truth, said):
    """The captioner's own caption without a wrong object that keeps most of the draft's right objects; the most probable of those."""
    home = C.words(draft); right = said(home) & truth; good = [t for t in pool if t != home and not said(t) - truth and not C.broken(t, home)]
    return max(good, key=lambda t: (len(said(t) & right), pool[t])) if good else ""


def captioner():
    from lcr.captioner import Captioner
    cap = Captioner(decoder_weights=str(config.CACHE / "ckpt/decoder_A.pt")); cap.model.requires_grad_(False); return cap


@torch.no_grad()
def pools(part, n, limit=0):
    from draws import log_prob
    from universal import ahead, seeds
    from zoom import encode
    dst = D / f"rt_pool_{part}of{n}.json"
    if dst.exists():
        return
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); said = lambda t: set(metric.mentions(t)) - SKIP; caps = {}
    for f in sorted(D.glob("u_captions_*of16.json")):
        caps |= cache.load_json(f)
    rows = {r["id"]: r for r in train_manifest(82783)}; wrong = [i for i in sorted(caps) if caps[i]["wrong"]]; todo = [rows[i] for i in wrong[part::n]][:limit or None]; cap = captioner(); out = []; print(len(caps), "images,", len(wrong), "with a wrong word", flush=True)
    for b, (part_rows, ims) in enumerate(ahead(todo, train_image, 4)):
        seeds(5, part, b); emb = encode(cap, ims); enc = emb.repeat_interleave(DRAWS, 0)
        with torch.autocast(cap.dev.type, torch.float16, enabled=cap.dev.type == "cuda"):
            texts = cap.decode(cap.model.text_decoder.generate(input_ids=torch.full((len(enc), 1), cap.bos, dtype=torch.long, device=cap.dev), encoder_hidden_states=enc, encoder_attention_mask=torch.ones(enc.shape[:2], dtype=torch.long, device=cap.dev), do_sample=True, max_new_tokens=30, min_new_tokens=5, eos_token_id=cap.sep, pad_token_id=cap.pad, **SAMPLING["n1"]))
        for k, r in enumerate(part_rows):
            own = list(dict.fromkeys([caps[r["id"]]["beam"], *texts[k * DRAWS:(k + 1) * DRAWS]])); lp = {C.words(t): v for t, v in zip(own, log_prob(cap, emb[k:k + 1], own))}; truth = metric.ground_truth(r["objects"], r["captions"])
            for s in ("beam", "n1", "n2"):
                d = caps[r["id"]][s]
                if said(d) - truth and (t := target(d, lp, truth, said)):
                    out.append(dict(id=r["id"], source=s, draft=d, target=t, wrong=True))
        if b % 50 == 0:
            print(b * 4, "/", len(todo), len(out), "pairs", flush=True)
    right = [i for i in sorted(caps) if not caps[i]["wrong"] and said(caps[i]["beam"])]; pick = np.random.default_rng([415, part]).permutation(len(right[part::n]))[:len(out)]; out += [dict(id=(i := right[part::n][k]), source="beam", draft=caps[i]["beam"], target=C.words(caps[i]["beam"]), wrong=False) for k in pick]
    cache.save_json(out, dst); print("pairs", len(out), flush=True)


def see(bs=48):
    import tagger
    rows = {r["id"]: r for r in train_manifest(82783)}; ids = sorted({q["id"] for f in D.glob("rt_pool_*.json") for q in cache.load_json(f)}); dev = config.device(); model, names = tagger.load(dev); s = tagger.predict(model, torch.utils.data.DataLoader(tagger.Images([rows[i] for i in ids], train_image, model.vision.config.image_size), bs, num_workers=8), dev); np.savez_compressed(D / "rt_see.npz", ids=np.array(ids), names=np.array(names), logits=s.astype(np.float32)); print(len(ids), "images seen")


# ---- evidence
class Records:
    """Evidence of the claims of a draft. seen: {image: logits}; belief(logit) -> P(in the image)."""
    def __init__(self, metric, names, kinds, belief):
        self.metric, self.names, self.at, self.kinds, self.belief = metric, names, {n: k for k, n in enumerate(names)}, kinds, belief

    def __call__(self, draft, logits, force=None):
        """[(object, word index, P, other object or '', P of it, action)]; force: {object: (P, other)} replaces what the eye says."""
        ws = claims.words(draft); said = set(self.metric.mentions(draft)); out = []
        for o, i in sorted(positions(self.metric, ws).items(), key=lambda x: x[1]):
            if o not in said or o in SKIP:
                continue
            if force and o in force:
                p, other = force[o]; q = .95 if other else 0.
            else:
                p = self.belief(logits[self.at[o]]); q, other = max(((self.belief(logits[self.at[n]]), n) for n in self.names if n not in said | SKIP and self.kinds.get(n) == self.kinds.get(o)), default=(0., "")); other = other if p < .5 and q >= .5 else ""
            out.append((o, i, p, other, q if other else 0., KEEP if p >= .5 else REPLACE if other else REMOVE))
        return out


class EyeEncoder(nn.Module):
    """Record -> token, as lcr.retell.EvidenceEncoder; the region is the image content that the captioner attended to."""
    def __init__(self, table, d=768):
        super().__init__(); self.register_buffer("table", table, persistent=False); self.claim, self.other = nn.Linear(d, d), nn.Linear(d, d); self.visual = nn.Sequential(nn.Linear(d + 2, d), nn.GELU(), nn.Linear(d, d)); self.action = nn.Embedding(4, d); self.norm = nn.LayerNorm(d); self.null = nn.Parameter(torch.randn(1, 1, d) * .02)

    def forward(self, e):
        t = self.claim(self.table[e["claim"]]) + self.other(self.table[e["other"].clamp_min(0)]) * (e["other"] >= 0)[..., None] + self.visual(torch.cat([e["look"], e["p"]], -1)) + self.action(e["action"]); t = self.norm(t); return torch.cat([self.null.expand(len(t), -1, -1), t], 1), torch.cat([torch.zeros_like(e["valid"][:, :1]), ~e["valid"]], 1)


class Retold(nn.Module):
    """Captioner + pathway."""
    def __init__(self, cap, names):
        super().__init__(); from lcr import look_v4
        emb = cap.model.text_decoder.get_input_embeddings().weight.detach(); table = torch.stack([emb[cap.tok(naming.WORD.get(n, n), add_special_tokens=False)["input_ids"]].mean(0) for n in names]).clone(); self.cap = [cap]; self.path = retell.RetellPathway(cap.model); self.path.encoder = EyeEncoder(table); self.path.to(cap.dev).install(cap.model.text_decoder); self.heads, self.sigma = look_v4.selection()[0]["heads"], config.LOOK_RULES_BY_KIND["thing"]["sigma"]; self.at = {n: k for k, n in enumerate(names)}

    @torch.no_grad()
    def evidence(self, emb, drafts, records, keep=None):
        """Padded tokens. Look: the captioner's own attention while it wrote the claimed word, over the 24 x 24 image tokens."""
        from lcr import look, look_v4
        cap = self.cap[0]; self.path.set_evidence(None); ids, mask = cap.encode_captions(drafts); attn, _ = cap.cross_attention(emb, ids.to(cap.dev)); R = max(1, max(len(r) for r in records)); B = len(drafts); e = dict(claim=torch.zeros(B, R, dtype=torch.long), other=torch.full((B, R), -1, dtype=torch.long), action=torch.zeros(B, R, dtype=torch.long), p=torch.zeros(B, R, 2), look=torch.zeros(B, R, emb.shape[-1]), valid=torch.zeros(B, R, dtype=torch.bool))
        for b, rec in enumerate(records):
            words, pos = cap.word_alignment(ids[b]); aligned = words == claims.words(drafts[b])
            for k, (o, i, p, other, q, a) in enumerate(rec):
                e["claim"][b, k], e["other"][b, k], e["action"][b, k], e["valid"][b, k] = self.at[o], self.at.get(other, -1), a, keep is None or bool(keep[b][k]); e["p"][b, k] = torch.tensor([p, q])
                if aligned and i < len(pos) and pos[i] < int(mask[b].sum()) - 1:
                    m = torch.from_numpy(look.smooth_map(look_v4.attention_map(attn[b], pos[i], int(mask[b].sum()) - 1, self.heads), self.sigma)).flatten().to(emb); e["look"][b, k] = (m[:, None] * emb[b, 1:]).sum(0).cpu()
        return {k: v.to(emb.device) for k, v in e.items()}


def belief():
    g = cache.load_json(HERE / "seeing_belief.json"); return lambda v: float(1 / (1 + np.exp(-(g["w"] * v + g["b"]))))


def pairs():
    Q = [q for f in sorted(D.glob("rt_pool_*.json")) for q in cache.load_json(f)]; ids = sorted({q["id"] for q in Q}); held = set(np.random.default_rng(7).permutation(ids)[:400].tolist()); return [q for q in Q if q["id"] not in held], [q for q in Q if q["id"] in held]


def loader(Q, rows, bs, seed=None, workers=6):
    from universal import ahead
    o = np.arange(len(Q)) if seed is None else np.random.default_rng(seed).permutation(len(Q)); yield from ahead([Q[k] for k in o], lambda q: train_image(rows[q["id"]]), bs, workers)


def report(model, held, rows, seen, rec, said, truth):
    """Held-out train2014 pairs: what the pathway does with real, missing and turned-round evidence."""
    cap = model.cap[0]; model.eval(); R = {}
    for arm in ("real", "none", "turned"):
        n = np.zeros(6)
        for Q, ims in loader(held, rows, 32):
            with torch.no_grad():
                from zoom import encode
                emb = encode(cap, ims); r = [rec(q["draft"], seen[q["id"]]) for q in Q]; r = [[] for _ in Q] if arm == "none" else [rec(q["draft"], seen[q["id"]], {o: (1 - p, "") for o, _, p, *_ in x}) for q, x in zip(Q, r)] if arm == "turned" else r; model.path.set_evidence(model.evidence(emb, [q["draft"] for q in Q], r)); T = cap.decode(cap.generate(emb))
            for q, t in zip(Q, T):
                bad = said(q["draft"]) - truth[q["id"]]; n += [q["wrong"], q["wrong"] and not bad & said(t), q["wrong"] and not said(t) - truth[q["id"]], not q["wrong"], not q["wrong"] and C.words(t) == C.words(q["draft"]), not q["wrong"] and bool(said(t) - truth[q["id"]])]
        R[arm] = dict(wrong_word_gone=round(n[1] / n[0], 3), no_wrong_object=round(n[2] / n[0], 3), right_draft_kept_verbatim=round(n[4] / n[3], 3), right_draft_spoiled=round(n[5] / n[3], 3)); print("  ", arm, R[arm], flush=True)
    model.train(); return R


def train(steps, bs, lr, seed, paired):
    from zoom import encode
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); said = lambda t: set(metric.mentions(t)) - SKIP; Z = np.load(D / "rt_see.npz"); names = list(map(str, Z["names"])); seen = dict(zip(map(str, Z["ids"]), Z["logits"])); rec = Records(metric, names, cache.load_json(coco.ROOT / "kinds.json"), belief()); rows = {r["id"]: r for r in train_manifest(82783)}; fit, held = pairs(); truth = {q["id"]: metric.ground_truth(rows[q["id"]]["objects"], rows[q["id"]]["captions"]) for q in held}
    torch.manual_seed(seed); rng = np.random.default_rng(seed); cap = captioner(); model = Retold(cap, names); P = [p for p in model.path.parameters() if p.requires_grad]; opt = torch.optim.AdamW(retell.optimiser_groups(model.path), lr=lr); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=.1); print(len(fit), "pairs,", sum(q["wrong"] for q in fit), "with a wrong word; held out", len(held), flush=True); log, run, step, t0, epoch = [], [], 0, time.time(), 0; model.train(); cap.model.eval()
    while step < steps:
        for Q, ims in loader(fit, rows, bs, [seed, epoch]):
            emb = encode(cap, ims); r = [rec(q["draft"], seen[q["id"]]) for q in Q]; back = [paired and q["wrong"] and rng.random() < .5 for q in Q]      # half of the wrong drafts come with evidence that confirms them, and then the draft itself is the target: only the evidence tells the two apart
            r = [rec(q["draft"], seen[q["id"]], {o: (.95, "") for o, *_ in x}) if t else x for q, x, t in zip(Q, r, back)]; e = model.evidence(emb, [q["draft"] for q in Q], r, [rng.random(len(x)) >= (.05 if paired else .15) for x in r]); model.path.set_evidence(e); ids, mask = cap.encode_captions([claims.hyphen(C.words(q["draft"]) if t else q["target"]) + " ." for q, t in zip(Q, back)])
            with torch.autocast(cap.dev.type, torch.bfloat16, enabled=cap.dev.type == "cuda"):
                loss = cap.decoder_forward(ids.to(cap.dev), mask.to(cap.dev), emb, labels=True).loss
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(P, 1.); opt.step(); sched.step(); step += 1; run.append(loss.item())
            if step % 100 == 0:
                print(f"step {step}/{steps} loss {np.mean(run[-100:]):.3f} {(time.time() - t0) / 60:.1f} min", flush=True)
            if step % 1000 == 0 or step == steps:
                log.append(dict(step=step, loss=float(np.mean(run[-500:])), held=report(model, held, rows, seen, rec, said, truth), gates=model.path.gates())); CKPT.parent.mkdir(exist_ok=True); torch.save(dict(state={k: v.half().cpu() for k, v in model.path.state_dict().items()}, names=names, log=log), CKPT)
            if step >= steps:
                break
        epoch += 1
    cache.save_json(log, HERE / f"retell_eye{TAG}_report.json")


def write(split):
    """Each doubted claim alone: its record says what the eye says, every other claim is kept. none: no evidence; false: the same with an absent object as the other one."""
    from zoom import encode
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); z = torch.load(CKPT, map_location="cpu", weights_only=False); cap = captioner(); model = Retold(cap, z["names"]); print(model.path.load_state_dict({k: v.float() for k, v in z["state"].items()}, strict=False)); model.eval(); rec = Records(metric, z["names"], cache.load_json(coco.ROOT / "kinds.json"), belief()); seen = {}
    for f in D.glob(f"tag_coco{split}?.npz"):
        q = np.load(f); assert list(map(str, q["names"])) == z["names"]; seen |= dict(zip(map(str, q["ids"]), q["logits"]))
    J, out, rng = cache.load_json(OUT / f"seeing_jobs_{split}.json"), {}, np.random.default_rng(415)
    for b in range(0, len(J), 16):
        Q = J[b:b + 16]; emb = encode(cap, [data.load_image(q["id"]) for q in Q]); base = [rec(q["draft"], seen[q["id"]]) for q in Q]; other = {q["key"]: next((x[3] for x in r if x[0] == q["word"]), "") for q, r in zip(Q, base)}
        for q in Q:
            truth = metric.ground_truth(coco.row(q["id"])["objects"], coco.row(q["id"])["captions"]) | set(metric.mentions(q["draft"])) | SKIP; pool = [n for n in z["names"] if n not in truth and rec.kinds.get(n) == rec.kinds.get(q["word"])] or [n for n in z["names"] if n not in truth]; out[q["key"]] = dict(id=q["id"], word=q["word"], draft=q["draft"], told=other[q["key"]], false_name=str(rng.choice(pool)))
        for arm in ("real", "none", "false"):
            say = lambda q: out[q["key"]]["false_name"] if arm == "false" else other[q["key"]]; r = [[] if arm == "none" else rec(q["draft"], seen[q["id"]], {o: (.95, "") if o != q["word"] else (.05, say(q)) for o, *_ in x}) for q, x in zip(Q, base)]
            with torch.no_grad():
                model.path.set_evidence(model.evidence(emb, [q["draft"] for q in Q], r)); [out[q["key"]].__setitem__(arm, t) for q, t in zip(Q, cap.decode(cap.generate(emb)))]
        if b % 160 == 0:
            print(b, "/", len(J), flush=True)
    cache.save_json(out, OUT / f"retell_eye{TAG}_{split}.json"); print("done", len(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["pools", "see", "train", "write"]); ap.add_argument("--part", type=int, nargs=2, default=(0, 1)); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--seed", type=int, default=415); ap.add_argument("--split", default="fit"); ap.add_argument("--paired", action="store_true", help="the evidence decides between the draft and the target"); a = ap.parse_args(); coco.register(); globals().update(CKPT=CKPT.with_name("retell_eye_paired.pt"), TAG="_paired") if a.paired else None
    pools(*a.part, a.limit) if a.cmd == "pools" else see() if a.cmd == "see" else train(a.steps, a.bs, a.lr, a.seed, a.paired) if a.cmd == "train" else write(a.split)
