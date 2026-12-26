"""Test N (PLAN.md): does the closer look help to tell wrong words from right ones? CPU.  analyse_N.py <margin> <readout>"""
import pickle
import sys
import types

import numpy as np
from transformers import BlipProcessor

from zoom import OUT, P, Vocabulary, cache, claims, config, data, trust

margin, READ = sys.argv[1], sys.argv[2]
cap = types.SimpleNamespace(tok=BlipProcessor.from_pretrained(config.BLIP_NAME).tokenizer); voc = Vocabulary(cap)
rows = {r["id"]: r for r in cache.load_json(P / "A_B_lcr4.json")}
sig, cons = cache.load_json(P / "A_B_look4_capsig.json"), cache.load_json(P / "A_B_look4_cons.json")
lab = {(x["id"], x["cls"]): x["label"] for x in cache.load_json(OUT / "ai_labels.json")}
VIEWS = ("look", "ctrl", "other", "det", "whole")
D = {(d["id"], d["cls"]): d for d in pickle.load(open(OUT / f"pilot_N_{margin}.pkl", "rb"))}


def value(d, v, r):
    x = d["lp"].get(f"{v}/{r}")
    if x is None:
        return np.nan
    return float(x[0]) if r in ("joint", "draft") else float(voc.share(x[0], x[1:], d["token"]))


def table(keys, y):
    F = {}
    for k in keys:
        c = next(c for c in rows[k[0]]["claims"] if c["cls"] == k[1]); f = trust.features(c, sig[k[0]])
        if f is None:
            f = [np.nan] * 4
        F.setdefault("base", []).append([f[0], cons[k[0]]["sample"].get(k[1], 0), *f[1:]])
        for v in VIEWS:
            for r in ("joint", "crop", "neutral"):
                F.setdefault(f"{v}/{r}", []).append(value(D[k], v, r))
        F.setdefault("full/neutral", []).append(value(D[k], "full", "neutral")); F.setdefault("area", []).append(D[k]["area"])
    return {k: np.array(v, float) for k, v in F.items()}


def auroc(s, y, w=None):
    """right above wrong; w: weights"""
    w = np.ones(len(y)) if w is None else w
    a, b = s[y], s[~y]
    m = (a[:, None] > b[None]) + .5 * (a[:, None] == b[None]); W = w[y][:, None] * w[~y][None]
    return float((m * W).sum() / W.sum()) if W.sum() else np.nan


def oof(X, y, g, reps=10):
    out = np.zeros(len(y))
    for s in range(reps):
        fold = np.random.default_rng(s).permutation(g.max() + 1)[g] % 5
        for k in range(5):
            m = trust.fit(X[fold != k], y[fold != k], ridge=.01); out[fold == k] += [trust.p_supported(m, x) for x in X[fold == k]]
    return out / reps


def boot(f, g, n=2000):
    rng = np.random.default_rng(415); v = [f(np.bincount(rng.integers(0, g.max() + 1, g.max() + 1), minlength=g.max() + 1)[g].astype(float)) for _ in range(n)]
    return f"{f(np.ones(len(g))):+.3f} [{np.nanquantile(v, .025):+.3f}, {np.nanquantile(v, .975):+.3f}]"


def report(name, keys, y):
    F = table(keys, y); keep = np.isfinite(F["base"]).all(1); y = np.asarray(y, bool)
    for v in ("look", "ctrl", "det"):
        keep &= np.isfinite(F[f"{v}/{READ}"])
    F = {k: v[keep] for k, v in F.items()}; y = y[keep]; g = np.unique([k[0] for k, q in zip(keys, keep) if q], return_inverse=True)[1]
    print(f"\n== {name}: right {y.sum()}, wrong {(~y).sum()}, images {g.max() + 1}")
    print(" single AUROC:", {n: round(auroc(F['base'][:, j], y), 3) for j, n in enumerate(("margin", "share", "lp", "vis_gain", "entropy"))}, "full/neutral", round(auroc(F["full/neutral"], y), 3))
    for r in ("joint", "crop", "neutral"):
        ok = np.isfinite(F[f"other/{r}"])
        print(f"   {r}:", {v: boot(lambda w: auroc(F[f'{v}/{r}'], y, w), g, 500) for v in VIEWS if v != "other"}, "other", round(auroc(F[f"other/{r}"][ok], y[ok]), 3))
    p = {"base": oof(F["base"], y, g)}
    extra = {v: [f"{v}/{READ}"] for v in ("look", "ctrl", "det", "whole")} | {"look+ctrl": [f"look/{READ}", f"ctrl/{READ}"]}
    for v, c in extra.items():
        p[v] = oof(np.c_[F["base"], *(F[k] for k in c)], y, g)
    print(" out-of-fold AUROC:", {k: round(auroc(v, y), 3) for k, v in p.items()})
    for a, b in (("look", "base"), ("look", "ctrl"), ("look", "det"), ("look", "whole"), ("det", "base"), ("ctrl", "base"), ("look+ctrl", "ctrl")):
        print(f"   {a} - {b}: {boot(lambda w: auroc(p[a], y, w) - auroc(p[b], y, w), g)}")
    s = F["area"] < .15
    if (~y[s]).sum() > 9:
        print(f"   small boxes: right {y[s].sum()} wrong {(~y[s]).sum()}; look - base {boot(lambda w: auroc(p['look'][s], y[s], w[s]) - auroc(p['base'][s], y[s], w[s]), g)}; look - ctrl {boot(lambda w: auroc(p['look'][s], y[s], w[s]) - auroc(p['ctrl'][s], y[s], w[s]), g)}")


if __name__ == "__main__":
    ks = [k for k in D if lab.get(k) in ("W", "C")]
    report("AI judge (not human)", ks, [lab[k] == "C" for k in ks])
    px = [(x["id"], x["cls"]) for x in cache.load_json(OUT / "judge_key.json")["proxy"]]; px = [k for k in dict.fromkeys(px) if k in D]
    report("reference mention (automatic proxy)", px, [k[1] in claims.reference_classes(data.references(k[0])) for k in px])
