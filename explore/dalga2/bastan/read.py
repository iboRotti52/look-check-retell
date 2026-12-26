"""Reads the blind verdicts of bastan_one: per kind of doubt and weighted by how often each kind occurs. CPU.   python read.py -> judged.json"""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; O = HERE.parents[2] / "output/judge/bastan_one"; load = lambda p: json.loads(p.read_text())
K, J, n = load(O / "key.json")["items"], load(O / "labels.json"), load(HERE / "tmp/counts.json"); v = lambda j, k, a: J[str(j + 1)][k["letters"][a]]; kind = [k["key"].split("|")[0].split(":")[1] for k in K]; R = {}; rng = np.random.default_rng(415)
for a, b in (("one_look", "LCR"), ("one", "LCR"), ("one", "one_look"), ("one_look", "B0"), ("LCR", "B0")):
    d = np.array([v(j, k, a)["score"] - v(j, k, b)["score"] for j, k in enumerate(K)], float); r = {}; boot = 0; share = 0
    for t in n:
        q = np.array([x == t for x in kind]); e = d[q]; r[t] = dict(better=int((e > 0).sum()), worse=int((e < 0).sum()), tie=int((e == 0).sum()), mean=round(float(e.mean()), 3), absent={x: sum(v(j, k, x)["absent"] for j, k in enumerate(K) if q[j]) for x in (b, a)}, broken={x: sum(v(j, k, x)["broken"] for j, k in enumerate(K) if q[j]) for x in (b, a)}); w = n[t] / sum(n.values()); boot = boot + w * e[rng.integers(0, len(e), (5000, len(e)))].mean(1); share += w * float((e < 0).mean() - (e > 0).mean())
    r["weighted"] = dict(mean=round(float(np.mean(boot)), 3), ci95=np.quantile(boot, [.025, .975]).round(3).tolist(), worse_minus_better=round(share, 3)); R[f"{a} vs {b}"] = r; print(a, "vs", b); [print("  ", t, x) for t, x in r.items()]
m = R["one_look vs LCR"]; ab = [sum(m[t]["absent"][x] / 1 * n[t] for t in n) for x in ("LCR", "one_look")]; ok = m["weighted"]["worse_minus_better"] <= .10 and ab[1] <= ab[0]; bad = [t for t in n if m[t]["worse"] > 2 * m[t]["better"]]; print("CONDITION:", "holds" if ok and not bad else "fails", "| kinds that keep their present repair:", bad); (HERE / "judged.json").write_text(json.dumps(R, indent=1))
