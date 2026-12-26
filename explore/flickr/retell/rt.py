"""Retell trained on two answers at one place (NOT.md): the draft is locked up to the claimed object, the image and the prefix are the same, only Check's record decides which of two continuations is right.

    python explore/flickr/retell/rt.py places [--limit N]        # GPU, half B -> data/cache/learned/rt2_places.pt
    python explore/flickr/retell/rt.py train [--steps 1200]      # GPU -> data/cache/ckpt/retell_two.pt, two_report.json (gate G1)
    python explore/flickr/retell/rt.py write --stems ...         # GPU: doubted words of sys_<stem>.json -> explore/flickr/retell/out/two_<stem>.json, arms below
    python explore/flickr/retell/rt.py cemplus --stems ...       # GPU: the same words by CEM+ -> out/cemplus_<stem>.json
Arms of write: frozen (no pathway), trained, none (pathway without a record), turned (the record says keep), elsewhere (the record shows another place), *_many: the best of 16 samples by the same Check.
Every arm sees the same prefix and the same image tokens (full image + Look's place enlarged).
"""
import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/learned"), str(ROOT / "explore/combined"), str(ROOT / "explore/cem"), str(ROOT / "explore/zoom"), str(ROOT / "explore/evidence"), str(ROOT), str(ROOT / "scripts")]
import eye_system as Y  # noqa: E402
import retell_eye as V  # noqa: E402
import spelling  # noqa: E402
import zoomed as Z  # noqa: E402
from claim_features import SAMPLING  # noqa: E402
from offlist_extract import named, positions  # noqa: E402
from universal import seeds  # noqa: E402
from zoom import elsewhere  # noqa: E402
from lcr import cache, chair, claims, coco, config, data, look, look_v4, naming, retell  # noqa: E402
from lcr.region_evidence import candidates, partition  # noqa: E402

C, D, OUT, CKPT = Y.C, config.CACHE / "learned", HERE / "out", config.CACHE / "ckpt/retell_two.pt"
SAMPLES, MARGIN, BETA, RATE, KEEP, REMOVE, REPLACE = 16, 1., .5, dict(person=.12, dog=.5), V.KEEP, V.REMOVE, V.REPLACE      # RATE: share of the two commonest objects of Flickr8k that is used


# ---- what every step shares
def context(cap=None):
    """Captioner, Look's rule, the present Check's belief and the word lists."""
    from lcr.region_evidence import RegionChecker
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); words = spelling.lexicon(); memo, ok = {}, {}
    return SimpleNamespace(cap=cap or V.captioner(), metric=metric, B=Y.E.belief(), rule=RegionChecker.load().bundle["look"], heads=look_v4.selection()[0]["heads"], sigma=config.LOOK_RULES_BY_KIND["thing"]["sigma"], kinds=cache.load_json(coco.ROOT / "kinds.json"),
                           said=lambda t: memo.setdefault(t, frozenset(set(metric.mentions(t)) - {"orange"})), real=lambda t: ok.setdefault(t, spelling.broken(t, words) is None))


def eye(split):
    z = np.load(D / f"tag_{split}.npz"); n = list(map(str, z["names"])); return {str(i): dict(zip(n, map(float, v))) for i, v in zip(z["ids"], z["logits"])}, n


def record(X, seen, draft):
    """Check's records of a draft: [(object, word index, P, other object or '', P of it, action)] in the order of the words."""
    return V.Records(X.metric, list(seen), X.kinds, X.B)(draft, np.array(list(seen.values())))


def turn(X, seen, draft, recs, word, action):
    """The records in which only the one of `word` is changed: what Check would have written had it (not) believed the word."""
    out = []
    for o, i, p, other, q, a in recs:
        if o == word and action == KEEP:
            p, other, q, a = max(p, 1 - p), "", 0., KEEP
        elif o == word:
            q, other = max(((X.B(seen[n]), n) for n in seen if n not in X.said(C.words(draft)) | V.SKIP and X.kinds.get(n) == X.kinds.get(o)), default=(0., "")); other = other if q >= .5 else ""; p, q, a = min(p, 1 - p), q if other else 0., REPLACE if other else REMOVE
        out.append((o, i, p, other, q, a))
    return out


def place(X, full, prop, draft, word):
    """(locked words, attention map over the 24 x 24 tokens, Look's box) of a claimed object, or None. full: (1, 577, d)."""
    ws = claims.words(draft); at = positions(X.metric, ws).get(word)
    if at is None:
        return None
    ids, mask = X.cap.encode_captions([draft]); words, pos = X.cap.word_alignment(ids[0])
    if words != ws or at >= len(pos):
        return None
    attn, _ = X.cap.cross_attention(full, ids.to(X.cap.dev)); m = look.smooth_map(look_v4.attention_map(attn[0], pos[at], int(mask.sum()) - 1, X.heads), X.sigma); top, _ = candidates(m, prop, "thing", X.rule)
    if not len(top):
        return None
    with named(ws[at], word):
        return Z.locked(draft, word), m, [float(v) for v in prop["boxes"][top[0]]]


def tokens(cap, words):
    return [cap.bos, *cap.tok(claims.hyphen(" ".join(words)), add_special_tokens=False)["input_ids"]]


def in_box(box, g=config.BLIP_GRID):
    """Even weight on the image tokens inside a box: the record of another place."""
    c = (np.arange(g) + .5) / g; m = ((c[None] >= box[0]) & (c[None] <= box[2]) & (c[:, None] >= box[1]) & (c[:, None] <= box[3])).astype(np.float32); return m if m.sum() else np.ones((g, g), np.float32)


def pixels(cap, ims):
    from zoom import encode
    return encode(cap, ims)


@torch.no_grad()
def crops(X, items):
    """Look's place enlarged and encoded. items: [(image, box)]"""
    return pixels(X.cap, [Z.crop(im, Z.square(np.asarray(b), im.size, Z.MARGIN)) for im, b in items])


@torch.no_grad()
def sample(cap, emb, pre, n=SAMPLES):
    """n captions for each of the places, whose prefixes have one length."""
    enc = emb.repeat_interleave(n, 0); start = torch.tensor(pre, device=emb.device).repeat_interleave(n, 0)
    with torch.autocast(cap.dev.type, torch.float16, enabled=cap.dev.type == "cuda"):
        t = cap.decode(cap.model.text_decoder.generate(input_ids=start, attention_mask=torch.ones_like(start), encoder_hidden_states=enc, encoder_attention_mask=torch.ones(enc.shape[:2], dtype=torch.long, device=cap.dev), do_sample=True, max_new_tokens=30, min_new_tokens=1, eos_token_id=cap.sep, pad_token_id=cap.pad, **SAMPLING["n1"]))
    return [t[k * n:(k + 1) * n] for k in range(len(pre))]


def passes(X, seen, draft, word, text):
    """The second Check: the word is gone, every object is believed, every word is one, nothing is broken."""
    t, home = C.words(text), C.words(draft); return bool(t) and t != home and word not in X.said(t) and not C.broken(t, home) and X.real(t) and all(X.B(seen[o]) >= .5 for o in X.said(t))


def best(X, seen, draft, word, texts, lp, other=""):
    """Of the captions that pass: keeps most believed objects of the draft, names the object that Check offers, is the most probable."""
    keep = {o for o in X.said(C.words(draft)) if o != word and X.B(seen[o]) >= .5}; ok = [t for t in texts if passes(X, seen, draft, word, t)]
    return max(ok, key=lambda t: (len(X.said(C.words(t)) & keep), other in X.said(C.words(t)) if other else False, lp[t]), default="")


# ---- the places of half B
def places(limit=0, minutes=10):
    from draws import log_prob
    X = context(); seen, names = eye("B"); rows = cache.load_json(config.CACHE / "pipeline/A_B_lcr4.json")[:limit or None]; blip, owl = cache.open_blip("train"), cache.OwlCache("train"); rng = np.random.default_rng(415); J, t0 = [], time.time()
    for b in range(0, len(rows), 32):
        part = rows[b:b + 32]; emb = torch.from_numpy(np.stack([np.asarray(blip[data.parse_id(r["id"])[1]]) for r in part])).float().to(X.cap.dev); seeds(9, b); more = sample(X.cap, emb, [[X.cap.bos]] * len(part), 2)
        for k, r in enumerate(part):
            prop = owl[data.parse_id(r["id"])[1]]
            for s, d in (("beam", r["draft"]), *(("n1", t) for t in dict.fromkeys(more[k]) if t != r["draft"])):
                if not X.real(C.words(d)):
                    continue
                for o in sorted(X.said(C.words(d))):
                    if rng.random() < RATE.get(o, 1.) and (w := place(X, emb[k:k + 1], prop, d, o)):
                        J.append(dict(id=r["id"], source=s, draft=d, word=o, pre=w[0], map=np.asarray(w[1], np.float32), box=w[2]))
        if b % 640 == 0:
            print("places", b, "/", len(rows), len(J), round((time.time() - t0) / 60, 1), "min", flush=True)
    by = {}
    for q in J:
        q["ids"] = tokens(X.cap, q["pre"]); by.setdefault(len(q["ids"]), []).append(q)
    out, n, parts = [], 0, [(q[s:s + 8], s) for q in by.values() for s in range(0, len(q), 8)]
    for j in rng.permutation(len(parts)):      # in random order, so that the clock may stop it anywhere
        part, s = parts[j]; full = torch.from_numpy(np.stack([np.asarray(blip[data.parse_id(p["id"])[1]]) for p in part])).float().to(X.cap.dev); z = crops(X, [(data.load_image(p["id"]), p["box"]) for p in part]).float(); seeds(10, len(part[0]["ids"]), s); T = sample(X.cap, torch.cat([full, z], 1), [p["ids"] for p in part])
        for k, p in enumerate(part):
            r = turn(X, seen[p["id"]], p["draft"], record(X, seen[p["id"]], p["draft"]), p["word"], REMOVE); other = next((x[3] for x in r if x[0] == p["word"]), ""); ok = [t for t in dict.fromkeys(T[k]) if passes(X, seen[p["id"]], p["draft"], p["word"], t)]; t = best(X, seen[p["id"]], p["draft"], p["word"], ok, dict(zip(ok, log_prob(X.cap, full[k:k + 1], ok))) if ok else {}, other)
            if t:
                out.append(dict(p, target=C.words(t), crop=z[k].half().cpu(), held=partition(p["id"]) == "cal"))
        n += len(part)
        if time.time() - t0 > 60 * minutes:
            print("stopped by the clock", flush=True); break
        if n % 400 < 8:
            print("answers", n, "/", len(J), len(out), round((time.time() - t0) / 60, 1), "min", flush=True)
    share = {o: sum(p["word"] == o for p in out) for o in RATE}; print(len(J), "places,", len(out), "with two answers,", share, "held out", sum(p["held"] for p in out)); torch.save(out, D / "rt2_places.pt")


# ---- model and training
class Two(torch.nn.Module):
    """Captioner + gated blocks of lcr/retell.py + the record encoder of retell_eye.py."""
    def __init__(self, cap, names):
        super().__init__(); emb = cap.model.text_decoder.get_input_embeddings().weight.detach(); table = torch.stack([emb[cap.tok(naming.WORD.get(n, n), add_special_tokens=False)["input_ids"]].mean(0) for n in names]).clone(); self.cap, self.at = [cap], {n: k for k, n in enumerate(names)}
        self.path = retell.RetellPathway(cap.model); self.path.encoder = V.EyeEncoder(table, emb.shape[1]); self.path.to(cap.dev).install(cap.model.text_decoder)

    def tell(self, full, recs, maps):
        """recs: records per row; maps: {object: attention map} per row. Sets the pathway's context (None in recs: no record)."""
        d, B, R = full.shape[-1], len(recs), max(1, max(len(r or []) for r in recs)); e = dict(claim=torch.zeros(B, R, dtype=torch.long), other=torch.full((B, R), -1, dtype=torch.long), action=torch.zeros(B, R, dtype=torch.long), p=torch.zeros(B, R, 2), look=torch.zeros(B, R, d), valid=torch.zeros(B, R, dtype=torch.bool))
        for b, r in enumerate(recs):
            for k, (o, _, p, other, q, a) in enumerate(r or []):
                e["claim"][b, k], e["other"][b, k], e["action"][b, k], e["valid"][b, k] = self.at[o], self.at.get(other, -1), a, True; e["p"][b, k] = torch.tensor([p, q])
                if o in maps[b]:
                    m = torch.from_numpy(np.asarray(maps[b][o], np.float32)).flatten().to(full); e["look"][b, k] = ((m / m.sum().clamp_min(1e-6))[:, None] * full[b, 1:]).sum(0).cpu()
        self.path.set_evidence({k: v.to(full.device) for k, v in e.items()})


def answers(X, seen, J):
    """For every place: ids and first scored position of the two captions, position of the word in the draft, place where they part, the two records. Places whose tokens do not line up are left out."""
    cap, out = X.cap, []
    for q in J:
        a, b = (cap.encode_captions([claims.hyphen(C.words(t)) + " ."])[0][0].tolist() for t in (q["draft"], q["target"])); n = len(q["ids"]); words, pos = cap.word_alignment(torch.tensor(a)); at = positions(X.metric, claims.words(q["draft"])).get(q["word"]); cut = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if a[:n] == b[:n] == q["ids"] and at is not None and at < len(pos) and pos[at] >= n and cut is not None and cut >= n:
            r = record(X, seen[q["id"]], q["draft"]); s = seen[q["id"]]; out.append(dict(q, a=a, b=b, at=pos[at], cut=cut, keep=turn(X, s, q["draft"], r, q["word"], KEEP), drop=turn(X, s, q["draft"], r, q["word"], REMOVE)))
    return out


def loss_of(model, part, emb, rng=None):
    """CE of both answers under their own record + BETA x margin of the parting words when the two records are exchanged."""
    cap, B = model.cap[0], len(part); L = max(len(q[k]) for q in part for k in "ab"); ids = torch.full((2 * B, L), cap.pad, dtype=torch.long); lab = torch.full((2 * B, L), -100)
    for j, (q, k) in enumerate([(q, k) for k in "ab" for q in part]):
        t = torch.tensor(q[k]); ids[j, :len(t)] = t; lab[j, len(q["ids"]):len(t)] = t[len(q["ids"]):]
    ids, lab = ids.to(cap.dev), lab.to(cap.dev); mask = (ids != cap.pad).long(); two = torch.cat([emb, emb]); full = two[:, :577]; maps = [{q["word"]: q["map"]} for q in part] * 2; keep, drop = [q["keep"] for q in part], [q["drop"] for q in part]
    with torch.autocast(cap.dev.type, torch.bfloat16, enabled=cap.dev.type == "cuda"):
        model.tell(full, keep + drop, maps); own = cap.decoder_forward(ids, mask, two).logits; model.tell(full, drop + keep, maps); crossed = cap.decoder_forward(ids, mask, two).logits
    ce = torch.nn.functional.cross_entropy(own[:, :-1].float().flatten(0, 1), lab[:, 1:].flatten(), ignore_index=-100, reduction="none").view(2 * B, -1); ce = (ce.sum(1) / (lab[:, 1:] >= 0).sum(1)).mean(); m, gap = retell.margin_loss(own, crossed, ids, [q["at"] for q in part] + [q["cut"] for q in part], [1.] * (2 * B), MARGIN); return ce + BETA * m, dict(ce=ce.item(), margin=m.item(), gap=gap.item())


def batches(J, bs, blip, dev, order):
    for s in range(0, len(order), bs):
        part = [J[k] for k in order[s:s + bs]]; full = torch.from_numpy(np.stack([np.asarray(blip[data.parse_id(q["id"])[1]]) for q in part])).float().to(dev); yield part, torch.cat([full, torch.stack([q["crop"] for q in part]).float().to(dev)], 1)


@torch.no_grad()
def exam(X, model, J, seen, blip):
    """Gate G1 on held-out places: does the continuation obey the record?"""
    model.eval(); R, by = {}, {}
    for k, q in enumerate(J):
        by.setdefault(len(q["ids"]), []).append(k)
    for arm in ("keep", "drop", "none", "frozen"):
        T = []
        for order in by.values():
            for part, emb in batches(J, 16, blip, X.cap.dev, order):
                model.path.set_evidence(None) if arm == "frozen" else model.tell(emb[:, :577], [None if arm == "none" else q[arm] for q in part], [{q["word"]: q["map"]} for q in part]); T += [(q["word"] in X.said(C.words(t)), passes(X, seen[q["id"]], q["draft"], q["word"], t), len(t.split()), next((x[3] for x in q["drop"] if x[0] == q["word"]), "") in X.said(C.words(t)), any(x[3] for x in q["drop"] if x[0] == q["word"])) for q, t in zip(part, Z.finish(X.cap, emb, [q["ids"] for q in part]))]
        v = np.array(T, float); R[arm] = dict(names_the_word=round(float(v[:, 0].mean()), 3), passes_check=round(float(v[:, 1].mean()), 3), words=round(float(v[:, 2].mean()), 2), writes_the_offered_name=round(float(v[v[:, 4] > 0, 3].mean()), 3) if v[:, 4].any() else None)
    model.path.set_evidence(None); model.train(); X.cap.model.eval(); return R


def train(steps, bs, lr, seed, minutes):
    X = context(); seen, names = eye("B"); blip = cache.open_blip("train"); Q = answers(X, seen, torch.load(D / "rt2_places.pt", weights_only=False)); fit, held = [q for q in Q if not q["held"]], [q for q in Q if q["held"]][:300]; print(len(fit), "places to learn from,", len(held), "held out", flush=True)
    torch.manual_seed(seed); rng = np.random.default_rng(seed); model = Two(X.cap, names); P = [p for p in model.path.parameters() if p.requires_grad]; opt = torch.optim.AdamW(retell.optimiser_groups(model.path), lr=lr); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=.1); log = dict(args=dict(steps=steps, bs=bs, lr=lr, seed=seed, margin=MARGIN, beta=BETA), places=[len(fit), len(held)], curve=[], before=exam(X, model, held, seen, blip)); print("before", log["before"], flush=True); model.train(); X.cap.model.eval(); step, run, t0 = 0, [], time.time()
    while step < steps:
        for part, emb in batches(fit, bs, blip, X.cap.dev, rng.permutation(len(fit))):
            loss, info = loss_of(model, part, emb); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(P, 1.); opt.step(); sched.step(); step += 1; run.append(info)
            if step % 100 == 0 or step == steps:
                m = {k: round(float(np.mean([r[k] for r in run[-100:]])), 3) for k in run[0]}; log["curve"].append(dict(step=step, **m)); print(step, "/", steps, m, round((time.time() - t0) / 60, 1), "min", flush=True)
            if step >= steps or time.time() - t0 > 60 * minutes:
                break
        if time.time() - t0 > 60 * minutes:
            print("stopped by the clock at", step, flush=True); break
    log |= dict(steps_done=step, after=exam(X, model, held, seen, blip), gates=model.path.gates()); [print(k, v) for k, v in log["after"].items()]; CKPT.parent.mkdir(exist_ok=True); torch.save(dict(state={k: v.half().cpu() for k, v in model.path.state_dict().items()}, names=names, log=log), CKPT); cache.save_json(log, HERE / "two_report.json")


# ---- the doubted words of the present system
def rows_of(stem):
    """The stored drafts with their S4 records; the job brings those of the doubted images (rows_<stem>.json), because the drafts packed for other jobs have no records."""
    f = HERE / f"rows_{stem}.json"; return {r["id"]: r for r in cache.load_json(f if f.exists() else Y.P / f"A_{stem}_lcr4.json")}


def doubted(X, stem):
    """[(image, doubt of sys_<stem>.json, the draft that Check read)]"""
    S = cache.load_json(Y.OUT / f"sys_{stem}.json"); raw = rows_of(stem); return [(i, v, S["spelt"].get(i, raw[i]["draft"])) for i, v in sorted(S["doubted"].items())]


def write(stems, limit=0):
    from draws import log_prob
    config.require_frozen(*stems); z = torch.load(CKPT, map_location="cpu", weights_only=False); X = context(); model = Two(X.cap, z["names"]); miss = model.path.load_state_dict({k: v.float() for k, v in z["state"].items()}, strict=False); assert not miss.unexpected_keys and not miss.missing_keys, miss; model.eval(); OUT.mkdir(exist_ok=True)
    for stem in stems:
        dst = OUT / f"two_{stem}.json"
        if dst.exists():
            continue
        seen, _ = eye(stem.split("-")[0]); out = {}
        for n, (i, v, draft) in enumerate(doubted(X, stem)[:limit or None]):
            o, s = v["word"], seen[i]
            if v["box"] is None:
                continue
            with torch.no_grad():
                im = data.load_image(i); full = pixels(X.cap, [im]).float(); model.path.set_evidence(None); w = place(X, full, dict(boxes=np.array([v["box"]], np.float32), objectness=np.ones(1, np.float32)), draft, o)
                if w is None:
                    continue
                pre, m, _ = w; box = v["box"]; ids = [tokens(X.cap, pre)]; emb = torch.cat([full, crops(X, [(im, box)]).float()], 1); r = record(X, s, draft); drop = turn(X, s, draft, r, o, REMOVE); other = next((x[3] for x in drop if x[0] == o), ""); e, many = {}, {}; away = in_box(elsewhere(box, im.size, Z.MARGIN, np.random.default_rng([415, *i.encode()]))[0])
                for arm, rec, mp in (("frozen", 0, m), ("trained", drop, m), ("none", None, m), ("turned", turn(X, s, draft, r, o, KEEP), m), ("elsewhere", drop, away)):
                    model.path.set_evidence(None) if arm == "frozen" else model.tell(full, [rec], [{o: mp}]); e[arm] = C.words(Z.finish(X.cap, emb, ids)[0])
                    if arm in ("frozen", "trained"):
                        seeds(11, n); many[arm] = list(dict.fromkeys([e[arm], *map(C.words, sample(X.cap, emb, ids)[0])]))
                model.path.set_evidence(None)      # the frozen captioner ranks both lists
                for arm, T in many.items():
                    ok = [t for t in T if passes(X, s, draft, o, t)]; e[f"{arm}_many"] = best(X, s, draft, o, ok, dict(zip(ok, log_prob(X.cap, full, [claims.hyphen(t) + "." for t in ok]))) if ok else {}, other); e[f"{arm}_share"] = round(len(ok) / len(T), 3)
            out[i] = dict(word=o, offered=other, draft=C.words(draft), text=e, passes={a: passes(X, s, draft, o, t) for a, t in e.items() if isinstance(t, str)})
            if n % 25 == 0:
                print(stem, n, flush=True)
        cache.save_json(out, dst); print(stem, len(out), {a: sum(v["passes"][a] for v in out.values()) for a in ("frozen", "trained", "none", "turned", "elsewhere", "frozen_many", "trained_many")}, flush=True)


def cemplus(stems, name="ours_cemplus_lcr4", limit=0):
    """CEM+ with the present Check's verdicts written into its own kind of record; a word outside its list enters through the same frozen word embeddings (as told.py)."""
    from human_gate import coco_object
    from per_claim import doubt_one
    from region_probe import iou
    from lcr import check, evidence, pipeline
    from lcr.region_evidence import RegionChecker
    config.require_frozen(*stems); X = context(); cap = X.cap; th = pipeline.thresholds(); q_ = RegionChecker.load().queries; det = check.Detector(); path = retell.RetellPathway(cap.model).to(cap.dev).install(cap.model.text_decoder); retell.load_pathway_state(path, torch.load(config.CACHE / f"ckpt/retell_{name}_A.pt", map_location=cap.dev)).eval(); emb_ = cap.model.text_decoder.get_input_embeddings().weight.detach(); table = path.encoder.class_table; OUT.mkdir(exist_ok=True)
    for stem in stems:
        dst = OUT / f"cemplus_{stem}.json"
        if dst.exists():
            continue
        seen, _ = eye(stem.split("-")[0]); rows = rows_of(stem); out = {}
        for i, v, draft in doubted(X, stem)[:limit or None]:
            if v["box"] is None:
                continue
            o, row = v["word"], rows[i]
            with torch.no_grad():
                im = data.load_image(i); full = pixels(cap, [im]).float(); path.set_evidence(None); w = place(X, full, dict(boxes=np.array([v["box"]], np.float32), objectness=np.ones(1, np.float32)), draft, o)
                if w is None:
                    continue
                prop = det.proposals([im])[0]; box = np.asarray(prop["boxes"], np.float32); at = lambda b: int(iou(np.asarray([b], np.float32), box)[0].argmax()); put = lambda t: dict(t, region=at(t["box"])) if t.get("region", -1) >= 0 else t; recs = [dict(put(r), regions=[put(t) for t in r["regions"]]) if r.get("regions") else put(r) for r in evidence.records_for(row, "ours", th)]; j = next((k for k, c in enumerate(row["claims"]) if coco_object(row["draft"], c, X.metric) == o), None)
                if j is None:      # no record of this word: the one Check would have written, two logits below its threshold
                    if o not in retell.CLASS_INDEX:
                        retell.CLASS_INDEX[o] = len(table); table = torch.cat([table, emb_[cap.tok(naming.WORD.get(o, o), add_special_tokens=False)["input_ids"]].mean(0, keepdim=True)]); path.encoder.class_table = table
                    t = dict(check="lcr", score_scale="raw_logit", claim=o, alt="", s_claim=-2., s_alt=0., s_image=0., excess=0., box=v["box"], region=at(v["box"]), verdict="uncertain", thresholds=dict(support=0., contradiction=0.)); recs = [r if r.get("tau_claim") is None or r["verdict"] != "contradicted" else evidence.endorse(r) for r in recs] + [dict(t, verdict="contradicted", action="remove", substitute="", tau_claim=0., regions=[t])]
                else:
                    recs = doubt_one(recs, j)
                path.set_evidence(retell.collate([evidence.features(row, "ours", th, prop, check.score(prop, q_), override=recs)[0]]).to(cap.dev)); e = C.words(Z.finish(cap, torch.cat([full, crops(X, [(im, v["box"])]).float()], 1), [tokens(cap, w[0])])[0]); path.set_evidence(None)
            out[i] = dict(word=o, draft=C.words(draft), own_record=j is not None, text=dict(trained=e), passes=dict(trained=passes(X, seen[i], draft, o, e)))
        cache.save_json(out, dst); print("CEM+", stem, len(out), "pass", sum(v["passes"]["trained"] for v in out.values()), "without a record of S4", sum(not v["own_record"] for v in out.values()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["places", "train", "write", "cemplus"]); ap.add_argument("--stems", nargs="+", default=[]); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--steps", type=int, default=1200); ap.add_argument("--bs", type=int, default=12); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--seed", type=int, default=415); ap.add_argument("--minutes", type=float, default=11); a = ap.parse_args(); coco.register()
    places(a.limit) if a.cmd == "places" else train(a.steps, a.bs, a.lr, a.seed, a.minutes) if a.cmd == "train" else write(a.stems, a.limit) if a.cmd == "write" else cemplus(a.stems, limit=a.limit)
