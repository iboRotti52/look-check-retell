"""Flickr8k-only Check against the drafts: a fresh Claude judge (protocol, "final_flickreye hakemi").   python read_eye.py TAG -> judged_<TAG>.json"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; J = HERE.parents[2] / "output/judge"; load = lambda p: json.loads(p.read_text()); tag = sys.argv[1]; K, L = load(J / tag / "key.json")["items"], load(J / f"{tag}_view/labels.json"); assert all(set(L[str(n + 1)]) == set(k["printed"]) for n, k in enumerate(K)); v = lambda n, k, a: L[str(n + 1)][k["letters"][a]]; R = {}
src = np.array([k["key"].split("|")[0] for k in K]); d = np.array([v(n, k, "LCR")["score"] - v(n, k, "B0")["score"] for n, k in enumerate(K)], float)
for name, q in [("all", src == src)] + [(s, src == s) for s in sorted(set(src))]:
    e, at = d[q], np.flatnonzero(q); ci = np.quantile(e[np.random.default_rng(415).integers(0, len(e), (5000, len(e)))].mean(1), [.025, .975]).round(2).tolist(); R[name] = dict(n=len(e), better=int((e > 0).sum()), worse=int((e < 0).sum()), tie=int((e == 0).sum()), mean=round(float(e.mean()), 2), ci95=ci, absent=[sum(v(n, K[n], a)["absent"] for n in at) for a in ("B0", "LCR")], broken=[sum(v(n, K[n], a)["broken"] for n in at) for a in ("B0", "LCR")]); print(name, R[name])
(HERE / f"judged_{tag}.json").write_text(json.dumps(R, indent=1))
[print(int(d[n]), "|", k["B0"], "=>", k["LCR"]) for n, k in enumerate(K) if d[n] <= -2][:1]
