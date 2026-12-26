"""Stored blind verdicts for pairs of captions of a texts file (arms A, B): python stored.py tmp/floor_texts.json LCR floor"""
import glob, json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; n_ = lambda t: " ".join(re.findall(r"[a-z0-9']+", t.lower())); V = {}
for f in glob.glob(str(ROOT / "output/judge/*/key.json")):
    K = json.load(open(f)); lab = Path(f).parent / "labels.json"
    if not (isinstance(K, dict) and "items" in K and lab.exists()): continue
    Y = json.load(open(lab))
    for n, k in enumerate(K["items"]):
        if isinstance(k, dict) and k.get("printed"):
            for a, t in k["printed"].items():
                v = Y.get(str(n + 1), {}).get(a, {})
                if "score" in v: V.setdefault((k["id"], n_(t)), {})[Path(f).parent.name] = v["score"]
S = json.load(open(HERE / sys.argv[1])); A, B = sys.argv[2:4]; b = w = e = m = 0
for k, v in S.items():
    i = k.split("|")[1]; x, y = V.get((i, n_(v[A])), {}), V.get((i, n_(v[B])), {}); both = set(x) & set(y)
    if both:
        d = sum(y[r] - x[r] for r in both) / len(both); b += d > 0; w += d < 0; e += d == 0; print(round(d, 1), sorted(both), k, "|", v[A], "=>", v[B])
    else: m += 1
print("better", b, "worse", w, "equal", e, "without a stored verdict", m)
import numpy as np
P = {}
for k, v in S.items():
    i = k.split("|")[1]; x, y = V.get((i, n_(v[A])), {}), V.get((i, n_(v[B])), {}); both = set(x) & set(y)
    if both: P.setdefault(i, []).append(sum(y[r] - x[r] for r in both) / len(both))
d = np.array([np.mean(q) for q in P.values()])
R = dict(better=b, worse=w, equal=e, no_verdict=m, pictures=len(d), pictures_better=int((d > 0).sum()), pictures_worse=int((d < 0).sum()), mean=round(float(d.mean()), 2) if len(d) else None, ci95=np.quantile(d[np.random.default_rng(415).integers(0, len(d), (5000, len(d)))].mean(1), [.025, .975]).round(2).tolist() if len(d) else None); print(R); json.dump(R, open(HERE / f"stored_{B}.json", "w"))
