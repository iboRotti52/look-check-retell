"""Reading of final_home by its registered gate.  -> judged_final_home.json"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; J = HERE.parents[2] / "output/judge"; load = lambda p: json.loads(p.read_text()); K, L = load(J / "final_home/key.json")["items"], load(J / "final_home_view/labels.json"); assert all(set(L[str(n + 1)]) == set(k["printed"]) for n, k in enumerate(K)); v = lambda n, a: L[str(n + 1)][K[n]["letters"][a]]; R = {}
kind = np.array([("GIT " if "-git" in k["key"] else "ours ") + k["key"].split("|")[0].split(":")[1] for k in K])
for a, b in (("both", "LCR"), ("both", "B0"), ("LCR", "B0")):
    for name, q in [("all", kind == kind)] + [(x, np.char.find(kind, x) >= 0) for x in ("ours", "GIT", "thing", "person")]:
        I = [n for n in np.flatnonzero(q) if K[n][a] != K[n][b]]
        if not I:
            continue
        d = np.array([v(n, a)["score"] - v(n, b)["score"] for n in I], float); _, g = np.unique([K[n]["id"] for n in I], return_inverse=True); w = np.random.default_rng(415).multinomial(g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), 5000)[:, g]
        R[f"{a} vs {b}, {name}"] = r = dict(n=len(I), better=int((d > 0).sum()), worse=int((d < 0).sum()), tie=int((d == 0).sum()), mean=round(float(d.mean()), 2), ci95=np.quantile(w @ d / np.maximum(w.sum(1), 1), [.025, .975]).round(2).tolist(), absent=[sum(v(n, x)["absent"] for n in I) for x in (b, a)], broken=[sum(v(n, x)["broken"] for n in I) for x in (b, a)]); print(f"{a} vs {b}, {name}", r)
m = R["both vs LCR, all"]; R["gate"] = bool(m["ci95"][0] > 0 and m["better"] >= 1.5 * m["worse"] and m["absent"][1] < m["absent"][0]); print("GATE", R["gate"]); (HERE / "judged_final_home.json").write_text(json.dumps(R, indent=1))
