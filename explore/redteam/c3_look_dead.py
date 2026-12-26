"""Is S4's contradiction a function of the image-wide score alone? And how much of B_cal can COCO's 80 classes see?"""
import sys, collections; sys.path[:0] = [".", "scripts"]
import numpy as np
from lcr import cache, chair, claims, config, data, subtract
from lcr.region_evidence import partition, CONFUSION_CLEAN
P = config.CACHE / "pipeline"
rows = cache.load_json(P / "A_B_lcr4.json"); sig = cache.load_json(P / "A_B_look4_capsig.json")
bad = n = 0; act = collections.Counter()
for r in rows:
    for c in r["claims"]:
        e = c["rec_att"]
        if c["kind"] == "person" or e["action"] == "skip" or e.get("tau_claim") is None: continue
        n += 1; con = e["action"] in ("replace", "remove"); bad += con != (e["s_image_veto"] < e["tau_claim"])
print("claims", n, "| S4 contradiction != (X_c < tau_c):", bad)
m = chair.Chair.load(config.DATA / "coco/chair_synonyms.txt")
el = cov = 0; cat = collections.Counter(); s4 = [0, 0]
cal = [r for r in rows if partition(r["id"]) == "cal"]
for r in cal:
    for c in r["claims"]:
        if subtract.eligible(c, sig[r["id"]]):
            k = bool(m.mentions(c["word"])); el += 1; cov += k
            if c["rec_att"]["action"] in ("replace", "remove"): s4[0] += 1; s4[1] += k
print("B_cal eligible thing claims", el, "in COCO-80", cov, "| S4-flagged", s4)
b0 = cache.load_json(P / "retell_eval_B_cal_B0.json")["captions"]
for s in ("S-s4", "S-arb", "S-arb+rep", "S-s4bel", "S-bel", "S-share", "LCR-Aplus", "LCR-R", "S-s4@rand", "S-bel@rand"):
    g = cache.load_json(P / f"retell_eval_B_cal_{s}.json")["captions"]
    ch = [i for i in g if g[i] != b0[i]]
    vis = sum(set(m.mentions(g[i])) != set(m.mentions(b0[i])) for i in ch)
    print(f"{s:12s} changed {len(ch):3d}  of which CHAIR can see {vis}")
