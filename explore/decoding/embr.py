"""Evidence-weighted minimum-Bayes-risk captioning (EMBR). Training-free; half B only.

    python explore/decoding/embr.py generate            # CUDA: 30 samples + 10 beams per B image (resumable)
    python explore/decoding/embr.py regenerate          # CUDA: continuations from before each distrusted phrase
    python explore/decoding/embr.py select              # CPU: beliefs and lambda on B_fit, all tables on B_cal
    python explore/decoding/embr.py select --cached     # CPU dry run on the two sample texts kept in *_cons.json

    y* = argmax_{y in pool} (1/|S|) sum_{s in S, s != y} sim(y, s) + lambda * sum_{objects c in y} (2 p_c - 1)
    p_c = sigma(w . [X_c - tau_c, share of S that names c, c in draft])   (fitted on B_fit, automatic reference proxy)

S: captions sampled from the frozen captioner (they stand in for human references); sim: CIDEr-style TF-IDF n-gram
cosine with a length penalty; X_c - tau_c: Check S4's image evidence margin. 2p-1 is the expected gain of naming c when
a right object is worth +1 and a wrong one -1. lambda: highest B_fit net among values
whose B_fit CIDEr is at most 3% under the draft's (the tolerance of docs/RETELL_S4_PROTOKOL.md).
"""
import argparse
import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np

from common import C, CLASS_INDEX, HERE, KIND, P, cache, claims, config, data, image_margins, references, rev
from edits import claim_index, drop_all, span
from lcr import guided, trust

OUT = HERE / "out"
N_SAMPLES, N_BEAMS = 30, 10
LAMBDAS = [0., .01, .03, .1, .3, 1.]
extract = lru_cache(maxsize=None)(lambda t: tuple(claims.extract(t)))
objects = lambda t: [c.cls for c in extract(t) if c.kind != "person"]
tok = lambda s: " ".join(claims.words(s))


def records(limit=0):
    rows = cache.load_json(P / "A_B_lcr4.json")
    if limit:                                                  # smoke test: both partitions represented
        rows = [r for r in rows if rev.partition(r["id"]) == "fit"][:limit] + [r for r in rows if rev.partition(r["id"]) == "cal"][:limit]
    return rows


# ------------------------------------------------------------------------------------------------ GPU stages
def captioner():
    from lcr.captioner import Captioner
    return Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt"))


def generate(a):
    import torch
    cap, mm = captioner(), cache.open_blip("train")
    path = OUT / f"samples{a.tag}.json"
    out = cache.load_json(path) if path.exists() else {}
    todo = [r["id"] for r in records(a.limit) if r["id"] not in out]
    for s in range(0, len(todo), a.bs):
        chunk = todo[s:s + a.bs]
        emb = torch.from_numpy(np.stack([mm[data.parse_id(i)[1]] for i in chunk])).float().to(cap.dev)
        torch.manual_seed(config.SEED + data.parse_id(chunk[0])[1])
        with torch.no_grad(), torch.autocast(cap.dev.type, torch.float16, enabled=cap.dev.type == "cuda"):
            sm = cap.decode(cap.generate(emb.repeat_interleave(N_SAMPLES, 0), num_beams=1, do_sample=True, top_p=.9, temperature=1.0))
            bm = cap.decode(cap.generate(emb, num_beams=N_BEAMS, num_return_sequences=N_BEAMS))
        for k, i in enumerate(chunk):
            out[i] = dict(samples=sm[k * N_SAMPLES:(k + 1) * N_SAMPLES], beams=bm[k * N_BEAMS:(k + 1) * N_BEAMS])
        if (s // a.bs) % 50 == 0:
            cache.save_json(out, path); print(s + len(chunk), "/", len(todo), flush=True)
    cache.save_json(out, path); print("samples ->", path, len(out))


def regenerate(a):
    """Two edit spans per image with a distrusted draft object: from the wrong noun, and from the start of its phrase."""
    import torch
    rows, S, bel = beliefs(a)
    cap, mm, out = captioner(), cache.open_blip("train"), {}
    for n, r in enumerate(rows):
        bad = [c for c in objects(r["draft"]) if bel(n, c) < .5]
        if not bad:
            continue
        ws = claims.words(r["draft"]); i = min(claim_index(ws, c) for c in bad); sp = span(ws, i)
        at = [m.start() for m in re.finditer("[a-z]+", r["draft"].lower())]      # keep the draft's own spelling and punctuation
        pre = {r["draft"][:at[k]].strip() if len(at) == len(ws) else " ".join(ws[:k]) for k in (i, sp[0] if sp else 0)}
        emb = torch.from_numpy(np.array(mm[data.parse_id(r["id"])[1]])).float().to(cap.dev)
        out[r["id"]] = sorted({guided.regenerate(cap, emb, dict(prefix=p, banned=bad)) for p in pre})
        if len(out) % 100 == 0:
            print(len(out), "images", flush=True)
    cache.save_json(out, OUT / f"regen{a.tag}.json"); print("regenerated", len(out))


# ------------------------------------------------------------------------------------------------ beliefs
def margins(rows):
    f = HERE / "margins_B.npy"
    every = [r["id"] for r in cache.load_json(P / "A_B_lcr4.json")]
    if not f.exists():
        np.save(f, image_margins(every).astype(np.float32))
    at = {i: k for k, i in enumerate(every)}
    return np.load(f)[[at[r["id"]] for r in rows]]


def beliefs(a, cols=(0, 1, 2)):
    """rows, sampled captions and p(n, class). cols: 0 detector margin, 1 sample share, 2 named by the draft."""
    rows = records(a.limit); mg = margins(rows)
    if a.cached:
        cons = cache.load_json(P / "A_B_look4_cons.json")
        S = [dict(samples=cons[r["id"]]["examples"], beams=[]) for r in rows]
        share = [cons[r["id"]]["sample"] for r in rows]
    else:
        d = cache.load_json(OUT / f"samples{a.tag}.json"); S = [d[r["id"]] for r in rows]; share = []
        for s in S:
            c = Counter(x for t in s["samples"] for x in {k.cls for k in extract(t)})
            share.append({k: v / len(s["samples"]) for k, v in c.items()})
    inside = [set(objects(r["draft"])) for r in rows]
    x, y = [], []
    for n, r in enumerate(rows):
        if rev.partition(r["id"]) != "fit":
            continue
        present = claims.reference_classes(references(r["id"]))
        for c in sorted(set(share[n]) | inside[n]):
            m = mg[n, CLASS_INDEX[c]]
            if KIND[c] != "person" and np.isfinite(m):
                x.append([m, share[n].get(c, 0.), c in inside[n]]); y.append(c in present)
    x, cols = np.array(x, float), list(cols)
    model = trust.fit(x[:, cols], np.array(y)); model["features"] = [("detector_margin", "sample_share", "in_draft")[k] for k in cols]
    fill = float(np.median(x[:, 0]))                           # classes S4 has no threshold for: neutral detector evidence

    def p(n, c):
        m = mg[n, CLASS_INDEX[c]]
        return trust.p_supported(model, np.array([m if np.isfinite(m) else fill, share[n].get(c, 0.), c in inside[n]], float)[cols])
    p.model = model
    return rows, S, p


# ------------------------------------------------------------------------------------------------ consensus
def ngrams(t, n):
    w = claims.words(t)
    return Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))


def document_frequencies():
    """From half A's references, the captions the decoder was trained on; B's references are not used."""
    ids = data_ids_A(); df = Counter()
    for i in ids:
        r = references(i)
        for n in range(1, 5):
            df.update({g for t in r for g in ngrams(t, n)})
    return df, math.log(len(ids))


def data_ids_A():
    perm = np.random.default_rng(config.SPLIT_SEED).permutation(6000)     # data.ids("A") without loading images
    return [data.image_id("train", int(i)) for i in sorted(perm[:3000])]


def similarity(ys, ss, df, logn):
    """(len(ys), len(ss)) mean over n=1..4 of TF-IDF cosines times the CIDEr-D length penalty (sigma 6)."""
    ly, ls = (np.array([len(claims.words(t)) for t in z], float) for z in (ys, ss))
    total = np.zeros((len(ys), len(ss)))
    for n in range(1, 5):
        gy, gs = [ngrams(t, n) for t in ys], [ngrams(t, n) for t in ss]
        voc = {g: k for k, g in enumerate(dict.fromkeys(g for c in gy + gs for g in c))}
        idf = np.array([logn - math.log(max(df[g], 1)) for g in voc])
        def mat(gs_):
            m = np.zeros((len(gs_), max(len(voc), 1)))
            for r, c in enumerate(gs_):
                for g, v in c.items():
                    m[r, voc[g]] = v * idf[voc[g]]
            return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
        total += mat(gy) @ mat(gs).T
    return total / 4 * np.exp(-(ly[:, None] - ls[None]) ** 2 / 72)


def consensus(sim, ys, ss):
    """Mean similarity to the samples, leaving out one copy of the caption itself."""
    own = np.array([[y == s for s in ss] for y in ys])
    has = own.any(1); own_sim = np.where(own, sim, 0).max(1)
    n = len(ss) - has
    return np.where(n > 0, (sim.sum(1) - np.where(has, own_sim, 0)) / np.maximum(n, 1), 0.)


# ------------------------------------------------------------------------------------------------ selection
def pools(rows, S, bel, regen):
    """Per image: captions, and whether each is an edit of the draft (index 0 is always the draft)."""
    out = []
    for n, r in enumerate(rows):
        edits = [r["draft"], *regen.get(r["id"], [])]
        free = [*S[n]["samples"], *S[n]["beams"]]
        cut = lambda t: drop_all(t, [c for c in objects(t) if bel(n, c) < .5])
        seen, texts, is_edit = set(), [], []
        for group, e in ((edits + [cut(t) for t in edits], True), (free + [cut(t) for t in free], False)):
            for t in group:
                if t and tok(t) not in seen:
                    seen.add(tok(t)); texts.append(t); is_edit.append(e)
        out.append((texts, np.array(is_edit)))
    return out


def select(a):
    from pycocoevalcap.cider.cider import Cider
    rows, S, bel = beliefs(a)
    _, _, bel_f = beliefs(a, (1, 2)); _, _, bel_d = beliefs(a, (0, 2))
    f = OUT / f"regen{a.tag}.json"
    regen = {} if a.cached or not f.exists() else cache.load_json(f)
    pool = pools(rows, S, bel, regen); df, logn = document_frequencies()
    cons, util = [], {"both": [], "share": [], "det": []}
    for n, (texts, _) in enumerate(pool):
        ss = S[n]["samples"] + ([rows[n]["draft"]] if a.cached else [])   # cached dry run has only two sample texts
        cons.append(consensus(similarity([tok(t) for t in texts], [tok(s) for s in ss], df, logn), [tok(t) for t in texts], [tok(s) for s in ss]))
        ob = [objects(t) for t in texts]
        for k, b in (("both", bel), ("share", bel_f), ("det", bel_d)):
            pc = {c: 2 * b(n, c) - 1 for c in dict.fromkeys(c for o in ob for c in o)}
            util[k].append(np.array([sum(pc[c] for c in o) for o in ob]))
    ids = [r["id"] for r in rows]; refs = {i: references(i) for i in ids}
    present = {i: claims.reference_classes(refs[i]) for i in ids}
    part = np.array([rev.partition(i) for i in ids]); ix = {k: np.flatnonzero(part == k) for k in ("fit", "cal")}

    def choose(lam, which="both", edit_only=False):
        o = []
        for n, (texts, e) in enumerate(pool):
            s = np.round(cons[n] + lam * util[which][n], 9)          # ties go to the earlier caption, draft first
            o.append(texts[int(np.argmax(np.where(e, s, -np.inf) if edit_only else s))])
        return o

    def measure(out, split):
        k = ix[split]; sub = [ids[j] for j in k]
        _, cid = Cider().compute_score({i: [tok(x) for x in refs[i]] for i in sub}, {ids[j]: [tok(out[j])] for j in k})
        cl = [extract(out[j]) for j in k]
        return np.c_[cid, [len(c) for c in cl], [sum(q.cls not in present[ids[j]] for q in c) for c, j in zip(cl, k)],
                     [guided.trace(rows[j], out[j], present[ids[j]]) for j in k]].astype(float)
    net = lambda t: 100 * (t[..., 5] - t[..., 7]) / t[..., 3]
    draft = [r["draft"] for r in rows]; base = {s: measure(draft, s) for s in ix}

    def tune(**kw):
        path = []
        for lam in LAMBDAS:
            m = measure(choose(lam, **kw), "fit"); path.append((lam, float(m[:, 0].mean()), float(net(m.sum(0)))))
        ok = [p for p in path if p[1] >= .97 * base["fit"][:, 0].mean()]
        return max(ok or path, key=(lambda p: p[2]) if ok else (lambda p: p[1]))[0], path

    distrusted = [[c for c in objects(d) if bel(n, c) < .5] for n, d in enumerate(draft)]
    systems = {"B0": draft, "DROP": [drop_all(d, b) or d for d, b in zip(draft, distrusted)],
               "DROP-nodetector": [drop_all(d, [c for c in objects(d) if bel_f(n, c) < .5]) or d for n, d in enumerate(draft)], "MBR": choose(0.)}
    tuned = {}
    for name, kw in {"EMBR": {}, "EMBR-edit": dict(edit_only=True), "EMBR-nodetector": dict(which="share"),
                     "EMBR-detectoronly": dict(which="det")}.items():
        lam, path = tune(**kw); tuned[name] = dict(lam=lam, B_fit_path=path); systems[name] = choose(lam, **kw)
    cal = [ids[j] for j in ix["cal"]]
    if not a.cached and not a.limit:                           # scripts/53 outputs on the same images, when present
        for g in sorted(P.glob("retell_eval_B_cal_*.json")):
            d = cache.load_json(g)
            if d["system"] != "B0" and set(cal) <= set(d["captions"]):
                systems[d["system"]] = [d["captions"].get(i, draft[n]) for n, i in enumerate(ids)]
    nb = len(cal); w = np.random.default_rng(config.SEED).multinomial(nb, np.full(nb, 1 / nb), size=2000)
    stat = lambda t: dict(CIDEr=t[..., 0] / nb, RUOR=100 * t[..., 2] / t[..., 1], net=net(t))
    per = {k: measure(v, "cal") for k, v in systems.items()}
    def diff(x, y):
        fx, fy, bx, by = stat(per[x].sum(0)), stat(per[y].sum(0)), stat(w @ per[x]), stat(w @ per[y])
        return {k: dict(diff=float(fx[k] - fy[k]), ci95=[float(q) for q in np.quantile(bx[k] - by[k], [.025, .975])]) for k in fx}
    res = {}
    for k, m in per.items():
        s = m.sum(0); st = stat(s)
        res[k] = dict({q: float(v) for q, v in st.items()}, repaired=100 * s[5] / s[4], lost=100 * s[7] / s[6],
                      claims_per_image=s[1] / nb, words=float(np.mean([len(claims.words(systems[k][j])) for j in ix["cal"]])),
                      changed=100 * float(np.mean([tok(systems[k][j]) != tok(draft[j]) for j in ix["cal"]])),
                      vs_B0=diff(k, "B0"), counts=[int(v) for v in s[3:]])
        q = res[k]; d = q["vs_B0"]
        print(f"{k:22s} CIDEr {q['CIDEr']:.3f} ({d['CIDEr']['diff']:+.3f} [{d['CIDEr']['ci95'][0]:+.3f},{d['CIDEr']['ci95'][1]:+.3f}]) RUOR {q['RUOR']:.1f} "
              f"repaired {q['repaired']:.1f} lost {q['lost']:.1f} net {q['net']:+.2f} [{d['net']['ci95'][0]:+.2f},{d['net']['ci95'][1]:+.2f}] "
              f"obj/img {q['claims_per_image']:.2f} words {q['words']:.1f} lam {tuned.get(k, {}).get('lam', '-')}")
    pairs = {f"EMBR vs {k}": diff("EMBR", k) for k in per if k not in ("EMBR", "B0")}
    pairs["DROP vs DROP-nodetector"] = diff("DROP", "DROP-nodetector")
    print("DROP vs DROP-nodetector", {q: (round(v["diff"], 3), [round(z, 3) for z in v["ci95"]]) for q, v in pairs["DROP vs DROP-nodetector"].items()})
    for k in ("MBR", "EMBR-nodetector"):
        print("EMBR vs", k, {q: (round(v["diff"], 3), [round(z, 3) for z in v["ci95"]]) for q, v in pairs[f"EMBR vs {k}"].items()})
    name = "cached_dryrun" if a.cached else f"B_cal{a.tag}"
    cache.save_json(dict(split="B_cal", images=nb, status="exploratory; automatic reference proxy, not a human error rate",
                         counts_order=["draft_claims", "unsupported", "repaired", "supported", "lost"], belief=bel.model, tuning=tuned,
                         systems=res, paired=pairs, captions={k: {ids[j]: v[j] for j in ix["cal"]} for k, v in systems.items()}), OUT / f"embr_{name}.json")
    print("->", OUT / f"embr_{name}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["generate", "regenerate", "select"])
    ap.add_argument("--limit", type=int, default=0, help="smoke test on this many images per partition")
    ap.add_argument("--bs", type=int, default=8, help="images per batch; 8 x 30 sequences in fp16")
    ap.add_argument("--cached", action="store_true")
    a = ap.parse_args(); a.tag = f"_smoke{a.limit}" if a.limit else ""
    OUT.mkdir(exist_ok=True)
    dict(generate=generate, regenerate=regenerate, select=select)[a.stage](a)
