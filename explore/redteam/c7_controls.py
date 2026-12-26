"""Controls on B_cal (reference proxy, descriptive): is the @rand twin below chance, and what does a matched-budget captioner-only rule do?"""
import sys; sys.path[:0] = [".", "scripts"]
import numpy as np
from lcr import cache, claims, config, data, subtract, trust
from lcr.region_evidence import partition
P = config.CACHE / "pipeline"; rows = [r for r in cache.load_json(P / "A_B_lcr4.json") if partition(r["id"]) == "cal"]
sig = cache.load_json(P / "A_B_look4_capsig.json"); share = {i: v["sample"] for i, v in cache.load_json(P / "A_B_look4_cons.json").items()}
M = dict(cache.load_json(config.RESULTS / "retell_belief.json"), arbiter=cache.load_json(config.RESULTS / "retell_trust.json"))
T = []
for r in rows:
    pres = claims.reference_classes(data.references(r["id"]))
    fl = {g: {c["cls"] for c in subtract.flagged(r, sig[r["id"]], share[r["id"]], M, g)} for g in ("S-s4", "S-bel")}
    for c in r["claims"]:
        if subtract.eligible(c, sig[r["id"]]):
            f = subtract.belief_features(c, sig[r["id"]], share[r["id"]])
            T.append((c["cls"] not in pres, c["cls"] in fl["S-s4"], c["cls"] in fl["S-bel"], f[0], sig[r["id"]][c["cls"]]["lp"], f[1], r["id"]))
w, s4, bel, mar, lp, sh = (np.array([t[j] for t in T]) for j in range(6)); w = w.astype(bool)
print("eligible", len(T), "proxy-wrong rate", w.mean().round(3))
for n, g in (("S-s4", s4), ("S-bel", bel)):
    g = g.astype(bool); print(f"{n}: flags {g.sum()}, precision {w[g].mean():.3f}; twin pool (unflagged) wrong rate {w[~g].mean():.3f} vs true random {w.mean():.3f}")
    for name, s in (("detector margin", mar), ("log p(word)", lp), ("sample share", sh)):
        o = np.argsort(s, kind="stable")[:g.sum()]; print(f"   same budget, lowest {name}: precision {w[o].mean():.3f}")
print("dev power, if the B_cal rate of CHAIR-visible S-s4 edits (4/635) holds: visible edits in 2,000 images", round(4 / 635 * 2000, 1),
      "| U half-width", round(196 * np.sqrt(4 / 635 * 2000) / 2000, 2), "| visible edits in 5,000", round(4 / 635 * 5000, 1))
