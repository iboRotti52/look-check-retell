"""Reads the three sheets by the gates of BEKLENTI.md: better >= 2 x worse, interval (by picture) > 0, absent not up.   python explore/dalga2/gecmis/read.py -> judged.json"""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; J = HERE.parents[2] / "output/judge"; R = {}
def read(tag, new, keep=lambda k: True):
    f = J / tag / "labels.json"
    if not f.exists(): print(tag, "no labels yet"); return
    K, L = json.load(open(J / tag / "key.json"))["items"], json.load(open(f)); P, a = {}, [0, 0]; b = w = n = 0
    for m, k in enumerate(K):
        if k[new] == k["LCR"] or not keep(k): continue
        x, y = L[str(m + 1)][k["letters"]["LCR"]], L[str(m + 1)][k["letters"][new]]; d = y["score"] - x["score"]; n += 1; b += d > 0; w += d < 0; a[0] += x["absent"]; a[1] += y["absent"]; P.setdefault(k["id"], []).append(d)
    if not n: return
    d = np.array([np.mean(v) for v in P.values()]); ci = np.quantile(d[np.random.default_rng(415).integers(0, len(d), (5000, len(d)))].mean(1), [.025, .975]).round(2).tolist(); return dict(n=n, better=b, worse=w, tie=n - b - w, mean=round(float(d.mean()), 2), ci95=ci, absent=a, passes=bool(b >= 2 * w and ci[0] > 0 and a[1] <= a[0]))
fl = lambda k: k["id"].startswith("validation")
for name, q in {"F verb floor, all (decides)": ("gecmis_fiil", "floor"), "F, cocodev": ("gecmis_fiil", "floor", lambda k: not fl(k)), "F, Flickr8k (must not be worse than better)": ("gecmis_fiil", "floor", fl), "E threshold .636, all (decides)": ("gecmis_esik", "raised"), "E, our captioner": ("gecmis_esik", "raised", lambda k: k["source"] == "beam"), "C third eye, cut": ("gecmis_ucuncu", "cut"), "C third eye, go": ("gecmis_ucuncu", "go"), "C third eye, own": ("gecmis_ucuncu", "own")}.items():
    r = read(*q)
    if r: R[name] = r; print(name, r)
json.dump(R, open(HERE / "judged.json", "w"), indent=1)
