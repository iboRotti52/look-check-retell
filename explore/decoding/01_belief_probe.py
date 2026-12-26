"""EXPLORATORY, cached data only: does 'how often do 10 samples say it' + detector tell supported claims apart?"""
import numpy as np
from common import *  # noqa
from lcr import trust
rows = cache.load_json(P / "A_B_lcr4.json"); sig = cache.load_json(P / "A_B_look4_capsig.json"); cons = cache.load_json(P / "A_B_look4_cons.json")
ids = [r["id"] for r in rows]
f = HERE / "margins_B.npy"
if not f.exists():
    np.save(f, image_margins(ids).astype(np.float32))
mg = np.load(f)
part = np.array([rev.partition(i) for i in ids]); present = [claims.reference_classes(references(i)) for i in ids]
# sanity: matches the recorded S4 image evidence
d = [abs(mg[n, CLASS_INDEX[c["cls"]]] - (c["rec_att"]["s_image_veto"] - c["rec_att"]["tau_claim"])) for n, r in enumerate(rows)
     for c in r["claims"] if c["kind"] != "person" and c["rec_att"].get("tau_claim") is not None and c["rec_att"].get("s_image_veto") is not None]
print("margin vs record: max abs diff", np.nanmax(d), "n", len(d))
X, Y, G = [], [], []
for n, r in enumerate(rows):
    for c in r["claims"]:
        x = trust.features(c, sig[r["id"]])
        if x is None: continue
        s = cons[r["id"]]["sample"].get(c["cls"], 0.); b = cons[r["id"]]["beam"].get(c["cls"], 0.)
        X.append([*x, s, b]); Y.append(c["cls"] in present[n]); G.append(n)
X, Y, G = map(np.array, (X, Y, G)); fit = part[G] == "fit"
print("fit", fit.sum(), "cal", (~fit).sum(), "cal unsupported", (~Y[~fit]).mean())
S = {}
for name, cols in dict(det=[0], trust=[0,1,2,3], freq=[4], det_freq=[0,4], trust_freq=[0,1,2,3,4], all=[0,1,2,3,4,5]).items():
    m = trust.fit(X[fit][:, cols], Y[fit]); p = np.array([trust.p_supported(m, x) for x in X[~fit][:, cols]]); S[name] = p
    act = p < .5; y = Y[~fit]
    print(f"{name:11s} AUROC {auroc(p, y):.3f}  act {act.sum()} wrong {(act&~y).sum()} right {(act&y).sum()} net {(act&~y).sum()-(act&y).sum()}")
# image bootstrap of the AUROC gain over the current trust model
g = G[~fit]; y = Y[~fit]; rng = np.random.default_rng(0); u = np.unique(g); at = {k: np.flatnonzero(g == k) for k in u}
for nm in ("trust_freq", "all"):
    bs = []
    for _ in range(1000):
        ix = np.concatenate([at[k] for k in rng.choice(u, len(u))]); bs.append(auroc(S[nm][ix], y[ix]) - auroc(S["trust"][ix], y[ix]))
    print(nm, "- trust AUROC 95% CI (images)", np.quantile(bs, [.025, .975]).round(3))
# any class said by any sample, not only draft classes: this is what caption selection needs
XX, YY, GG = [], [], []
for n, i in enumerate(ids):
    for c, s in cons[i]["sample"].items():
        if KIND[c] == "person": continue
        k = CLASS_INDEX[c]
        if np.isfinite(mg[n, k]): XX.append([mg[n, k], s]); YY.append(c in present[n]); GG.append(n)
XX, YY, GG = map(np.array, (XX, YY, GG)); ft = part[GG] == "fit"
print("candidate classes: fit", ft.sum(), "cal", (~ft).sum(), "supported", YY[~ft].mean())
for name, cols in dict(det=[0], freq=[1], both=[0, 1]).items():
    m = trust.fit(XX[ft][:, cols], YY[ft]); p = np.array([trust.p_supported(m, x) for x in XX[~ft][:, cols]])
    print(f"  {name:5s} AUROC {auroc(p, YY[~ft]):.3f}", "w", np.round(m["w"], 2))
