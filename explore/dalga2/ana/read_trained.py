"""Reading of final_trained by the registered gates (protocol, "Eğitilmiş Retell, iki cevap tek yerde").   -> judged_final_trained.json"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; J = HERE.parents[2] / "output/judge"; load = lambda p: json.loads(p.read_text()); K, L = load(J / "final_trained/key.json")["items"], load(J / "final_trained_view/labels.json"); assert all(set(L[str(n + 1)]) == set(k["printed"]) for n, k in enumerate(K)); v = lambda n, k, a: L[str(n + 1)][k["letters"][a]]; R = {}
src = np.array(["Flickr8k " + ("GIT" if "git" in k["key"] else "ours") if "validation" in k["key"] else "COCO " + ("GIT" if "git" in k["key"].split("|")[0] else "ours") for k in K])
for a, b in (("trained", "LCR"), ("trained", "B0"), ("LCR", "B0")):
    for name, q in [("all", src == src)] + [(s, src == s) for s in sorted(set(src))]:
        I = [n for n in np.flatnonzero(q) if K[n][a] != K[n][b]]; d = np.array([v(n, K[n], a)["score"] - v(n, K[n], b)["score"] for n in I], float); _, g = np.unique([K[n]["id"] for n in I], return_inverse=True); w = np.random.default_rng(415).multinomial(g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), 5000)[:, g]
        R[f"{a} vs {b}, {name}"] = r = dict(n=len(I), better=int((d > 0).sum()), worse=int((d < 0).sum()), tie=int((d == 0).sum()), mean=round(float(d.mean()), 3), ci95=np.quantile(w @ d / np.maximum(w.sum(1), 1), [.025, .975]).round(3).tolist(), absent=[sum(v(n, K[n], x)["absent"] for n in I) for x in (b, a)], broken=[sum(v(n, K[n], x)["broken"] for n in I) for x in (b, a)]); print(f"{a} vs {b}, {name}", r)
m = R["trained vs LCR, all"]; R["G4"] = m["ci95"][0] > -.25 and m["absent"][1] <= m["absent"][0] + 3; print("G4 holds:", R["G4"]); (HERE / "judged_final_trained.json").write_text(json.dumps(R, indent=1))
