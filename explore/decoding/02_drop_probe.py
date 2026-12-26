"""EXPLORATORY, no GPU: phrase deletion gated by P(supported); real captions, real CIDEr, B_cal. Rule fixed at p<0.5."""
import numpy as np
from common import *  # noqa
from edits import drop_phrase
from lcr import trust, guided
from pycocoevalcap.cider.cider import Cider
rows = cache.load_json(P / "A_B_lcr4.json"); sig = cache.load_json(P / "A_B_look4_capsig.json"); cons = cache.load_json(P / "A_B_look4_cons.json")
def feats(r):
    for c in r["claims"]:
        x = trust.features(c, sig[r["id"]])
        if x is not None: yield c, [*x, cons[r["id"]]["sample"].get(c["cls"], 0.)]
X, Y = [], []
for r in rows:
    if rev.partition(r["id"]) == "fit":
        pr = claims.reference_classes(references(r["id"]))
        for c, x in feats(r): X.append(x); Y.append(c["cls"] in pr)
X, Y = np.array(X), np.array(Y); COL = dict(trust=[0,1,2,3], trust_freq=[0,1,2,3,4], freq=[4], det_freq=[0,4]); M = {k: trust.fit(X[:, v], Y) for k, v in COL.items()}
cal = [r for r in rows if rev.partition(r["id"]) == "cal"]; ids = [r["id"] for r in cal]; refs = {i: references(i) for i in ids}
pres = {i: claims.reference_classes(refs[i]) for i in ids}; tok = lambda s: " ".join(claims.words(s))
gts = {i: [tok(x) for x in refs[i]] for i in ids}
def run(k):
    out, n, cut = {}, 0, 0
    for r in cal:
        t = r["draft"]
        for c, x in feats(r):
            if trust.p_supported(M[k], np.array(x)[COL[k]]) < .5:
                n += 1; new = drop_phrase(t, c["cls"])
                if new: t = new; cut += 1
        out[r["id"]] = t
    return out, n, cut
def measure(g):
    cid = Cider().compute_score(gts, {i: [tok(g[i])] for i in ids})[1]
    return np.c_[cid, [guided.trace(r, g[r["id"]], pres[r["id"]]) for r in cal]]
base = measure({r["id"]: r["draft"] for r in cal}); w = np.random.default_rng(415).multinomial(len(ids), np.full(len(ids), 1/len(ids)), 2000)
print("draft CIDEr", base[:, 0].mean().round(4), "claims", base[:, 1].sum())
for k in M:
    g, n, cut = run(k); m = measure(g); d = m[:, 0] - base[:, 0]; b = w @ m
    net = 100*(b[:, 3]-b[:, 5])/b[:, 1]; s = m.sum(0)
    print(f"{k:10s} distrusted {n} cut {cut} repaired {s[3]:.0f}/{s[2]:.0f} lost {s[5]:.0f}/{s[4]:.0f} net {100*(s[3]-s[5])/s[1]:.2f} CI {np.quantile(net,[.025,.975]).round(2)} dCIDEr {d.mean():+.4f} CI {np.quantile(w@d/len(ids),[.025,.975]).round(4)}")
ex = [(r["draft"], run_t) for r in cal for run_t in [g[r["id"]]] if run_t != r["draft"]][:14]
for a, b in ex: print("-", a, "\n   ->", b)
