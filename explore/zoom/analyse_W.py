"""Test W (PLAN.md): what a rewrite under each view does to wrong and right words (AI-judged claims, not human). CPU."""
import json
import sys

import numpy as np

from zoom import OUT, claims

D = json.load(open(OUT / f"rewrite_{sys.argv[1]}.json")); y = np.array([d["label"] == "C" for d in D]); rng = np.random.default_rng(415)
ident = np.unique([d["id"] for d in D], return_inverse=True)[1]; n = ident.max() + 1
print("claims: wrong", (~y).sum(), "right", y.sum(), "images", n)


def ci(f):
    v = []
    for _ in range(2000):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[ident].astype(float)
        v.append(f(w))
    return f"{f(np.ones(len(D))):+.3f} [{np.nanquantile(v, .025):+.3f}, {np.nanquantile(v, .975):+.3f}]"


mean = lambda x, w: (x * w).sum() / max(w.sum(), 1e-9)
gone = {v: np.array([d["cls"] not in {c.cls for c in claims.extract(d["cand"][f"re_{v}"])} for d in D], float) for v in ("full", "look", "ctrl", "det")}
for v, g in gone.items():
    print(f"{v}: wrong words gone {int(g[~y].sum())}/{(~y).sum()}, right words gone {int(g[y].sum())}/{y.sum()}; share difference {ci(lambda w: mean(g[~y], w[~y]) - mean(g[y], w[y]))}")
print("look - ctrl, wrong gone:", ci(lambda w: mean((gone['look'] - gone['ctrl'])[~y], w[~y])), " right gone:", ci(lambda w: mean((gone['look'] - gone['ctrl'])[y], w[y])))


def auroc(s, w):
    a, b = s[y], s[~y]; m = (a[:, None] > b[None]) + .5 * (a[:, None] == b[None]); W = w[y][:, None] * w[~y][None]
    return (m * W).sum() / max(W.sum(), 1e-9)


# the draft's lead over the best candidate that drops the word, under each view; the candidate list is the same for all views
S = {}
for v in ("full", "look", "ctrl", "det"):
    lead = []
    for d in D:
        alt = [d["score"][v][k] for k, t in d["cand"].items() if k != "draft" and k != "re_det" and d["cls"] not in {c.cls for c in claims.extract(t)}]
        lead.append(d["score"][v]["draft"] - max(alt) if alt else np.nan)
    S[v] = np.array(lead)
ok = np.isfinite(S["full"]); print("claims with an alternative: wrong", (ok & ~y).sum(), "right", (ok & y).sum())
y, ident0, ident = y[ok], ident, ident[ok]; S = {v: s[ok] for v, s in S.items()}; D = [d for d, k in zip(D, ok) if k]
for v, s in S.items():
    print(f"{v}: AUROC of the draft's lead {ci(lambda w: auroc(s, w))}; draft loses on wrong {(s[~y] < 0).sum()}/{(~y).sum()}, right {(s[y] < 0).sum()}/{y.sum()}")
print("look - full", ci(lambda w: auroc(S['look'], w) - auroc(S['full'], w)), " look - ctrl", ci(lambda w: auroc(S['look'], w) - auroc(S['ctrl'], w)), " look - det", ci(lambda w: auroc(S['look'], w) - auroc(S['det'], w)))
