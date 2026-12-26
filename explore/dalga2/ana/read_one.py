"""The registered reading of "one repair" against the chain (protocol, "Hakem değişikliği"): fresh Claude judges, kinds weighted by how often they occur among the captions that differ.   python read_one.py TAG [counts from the sheet itself]  -> judged_<TAG>.json"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; J = HERE.parents[2] / "output/judge"; load = lambda p: json.loads(p.read_text()); tag = sys.argv[1]; K, L = load(J / tag / "key.json")["items"], load(J / f"{tag}_view/labels.json"); assert all(set(L[str(n + 1)]) == set(k["printed"]) for n, k in enumerate(K))
v = lambda n, k, a: L[str(n + 1)][k["letters"][a]]; kind = np.array([k["key"].split("|")[0].split(":")[1] for k in K]); src = np.array([k["key"].split(":")[0] for k in K]); every = {t: int((kind == t).sum()) for t in ("object", "action", "word")}; n_all = load(HERE.parent / "bastan/tmp/counts.json") if tag == "bastan_rest" else every; R = {}
for a, b in (("one_look", "LCR"), ("one_look", "B0"), ("LCR", "B0")):
    d = np.array([v(n, k, a)["score"] - v(n, k, b)["score"] for n, k in enumerate(K)], float); r = {}
    for name, q in [(t, kind == t) for t in every if every[t]] + [(s, src == s) for s in sorted(set(src))] + [("all", kind == kind)]:
        e = d[q]; at = np.flatnonzero(q); r[name] = dict(better=int((e > 0).sum()), worse=int((e < 0).sum()), tie=int((e == 0).sum()), mean=round(float(e.mean()), 3), absent=[sum(v(n, K[n], x)["absent"] for n in at) for x in (b, a)], broken=[sum(v(n, K[n], x)["broken"] for n in at) for x in (b, a)])
    rng = np.random.default_rng(415); r["all"]["ci95"] = np.quantile(d[rng.integers(0, len(d), (5000, len(d)))].mean(1), [.025, .975]).round(3).tolist(); tot = sum(n_all[t] for t in every if every[t]); w = {t: n_all[t] / tot for t in every if every[t]}; r["weighted_worse_minus_better"] = round(sum(w[t] * (r[t]["worse"] - r[t]["better"]) / every[t] for t in w), 3); r["weighted_absent"] = [round(sum(w[t] * r[t]["absent"][x] / every[t] for t in w), 3) for x in (0, 1)]; R[f"{a} vs {b}"] = r; print(a, "vs", b); [print("  ", t, x) for t, x in r.items()]
m = R["one_look vs LCR"]; bad = [t for t in every if every[t] and m[t]["worse"] > 2 * m[t]["better"]]; ok = m["weighted_worse_minus_better"] <= .10 and m["weighted_absent"][1] <= m["weighted_absent"][0]; R["condition"] = dict(holds=bool(ok), kinds_that_fail=bad); print("CONDITION", R["condition"]); (HERE / f"judged_{tag}.json").write_text(json.dumps(R, indent=1))
