"""Reading of final_words by its registered gate: the action step and the choice of the candidate apart.  -> judged_final_words.json"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; J = HERE.parents[2] / "output/judge"; load = lambda p: json.loads(p.read_text()); K, L = load(J / "final_words/key.json")["items"], load(J / "final_words_view/labels.json"); assert all(set(L[str(n + 1)]) == set(k["printed"]) for n, k in enumerate(K)); v = lambda n, a: L[str(n + 1)][K[n]["letters"][a]]; R = {}
kind = np.array([("GIT " if "-git" in k["key"] else "ours ") + k["key"].split("|")[0].split(":")[1] for k in K]); fault = lambda x: x["absent"] + x["broken"]
for a, b in (("both", "LCR"), ("both", "B0")):
    for name, q in [("all", kind == kind)] + [(x, np.char.find(kind, x) >= 0) for x in ("act", "say", "ours", "GIT")]:
        I = [n for n in np.flatnonzero(q) if K[n][a] != K[n][b]]
        if not I:
            continue
        d = np.array([v(n, a)["score"] - v(n, b)["score"] for n in I], float); _, g = np.unique([K[n]["id"] for n in I], return_inverse=True); w = np.random.default_rng(415).multinomial(g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), 5000)[:, g]
        R[f"{a} vs {b}, {name}"] = r = dict(n=len(I), better=int((d > 0).sum()), worse=int((d < 0).sum()), tie=int((d == 0).sum()), mean=round(float(d.mean()), 2), ci95=np.quantile(w @ d / np.maximum(w.sum(1), 1), [.025, .975]).round(2).tolist(), fault=[sum(fault(v(n, x)) for n in I) for x in (b, a)]); print(f"{a} vs {b}, {name}", r)
gate = lambda m: bool(m["ci95"][0] > 0 and m["better"] >= 1.5 * m["worse"] and m["fault"][1] <= m["fault"][0])
R["gate"] = {x: gate(R[f"both vs LCR, {x}"]) for x in ("all", "act", "say") if f"both vs LCR, {x}" in R}; print("GATE", R["gate"]); (HERE / "judged_final_words.json").write_text(json.dumps(R, indent=1))
