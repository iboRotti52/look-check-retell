"""Blind verdicts of the number edits (tag sorulmayan_number): confirmed by the matcher (primary), all, rejected. CPU. -> judge_number.json"""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; O = H.parents[2] / "output/judge/sorulmayan_number"; L = lambda f: json.load(open(f)); K, Y, G = L(O / "key.json")["items"], L(O / "labels.json"), L(H / "tmp/number_texts.json"); R = {}
for name, f in dict(confirmed=lambda k: k["key"] in G, all=lambda k: True, rejected=lambda k: k["key"] not in G).items():
    q = [(Y[str(n + 1)][k["letters"]["number"]], Y[str(n + 1)][k["letters"]["LCR"]]) for n, k in enumerate(K) if f(k)]; d = np.array([a["score"] - b["score"] for a, b in q]); ci = np.quantile(d[np.random.default_rng(415).integers(0, len(d), (5000, len(d)))].mean(1), [.025, .975]).round(2).tolist(); b, w = int((d > 0).sum()), int((d < 0).sum()); ab = [sum(y["absent"] for _, y in q), sum(x["absent"] for x, _ in q)]
    R[name] = dict(n=len(q), better=b, worse=w, tie=len(q) - b - w, mean=round(float(d.mean()), 2), ci95=ci, absent=ab, broken=[sum(y["broken"] for _, y in q), sum(x["broken"] for x, _ in q)], passes=bool(b >= 2 * w and ci[0] > 0 and ab[1] <= ab[0])); print(name, R[name])
json.dump(R, open(H / "judge_number.json", "w"), indent=1)
