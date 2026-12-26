"""The number slot: (1) exam.json, (2) the 106 number edits that boxes proposed and a blind reader judged: does the matcher's minimal pair keep the good ones? CPU. -> number_check.json"""
from read import *
E = ROOT / "explore/roots/eylem_sayi"; X = {}; seen = set(); O = {}
for a, b in (("number_judge_key", "number_judged"), ("number_judge_up_key", "number_judged_up")):
    K, Y = L(E / f"{a}.json"), L(E / f"{b}.json")
    for n, t in enumerate(K):
        v = Y[str(n + 1)]; w = 0 if v == "=" else 1 if (v == "A") == bool(t["flip"]) else -1; z = Z.get(t["image"], {})
        if t["old"] in z and t["new"] in z: X[t["image"], t["old"], t["new"]] = (z[t["new"]] - z[t["old"]], w, t["stated"], t["best"], math.log(t["p_best"] / (t["p_stated"] + .01)), t["source"])
R = list(X.values()); m, w, k = (np.array([r[c] for r in R]) for c in (0, 1, 4)); print(len(R), "edits:", (w > 0).sum(), "better", (w < 0).sum(), "worse", (w == 0).sum(), "same"); q = w != 0
print("does the matcher's margin tell better from worse? AUROC", boot(w[q] > 0, m[q]), "| the boxes' own odds", boot(w[q] > 0, k[q]))
O["auc"] = dict(matcher=boot(w[q] > 0, m[q]), boxes=boot(w[q] > 0, k[q]))
up = np.array([r[3] + 1 > r[2][0] or (r[2][0] == 2 and r[3] >= 2) for r in R]); two = np.array([r[2][0] == 2 and not r[2][1] for r in R])
for nm, g in dict(all=np.ones(len(R), bool), raised=up, lowered=~up, stated_two=two, beam=np.array([r[5] == "beam" for r in R])).items():
    O[nm] = {c: [int((w[g & (m > c)] > 0).sum()), int((w[g & (m > c)] < 0).sum()), int((w[g & (m > c)] == 0).sum())] for c in (-99, 0, 1, 2, 3)} | {"rejected (margin <= 0)": [int((w[g & (m <= 0)] > 0).sum()), int((w[g & (m <= 0)] < 0).sum())]}; print(f"{nm:11s} better/worse/same by margin", O[nm])
json.dump(O, open(HERE / "number_check.json", "w"), indent=1)
