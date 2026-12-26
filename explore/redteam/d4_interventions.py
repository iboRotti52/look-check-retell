import json, sys; sys.path[:0] = [".", "scripts"]
import numpy as np
from lcr import claims
from lcr.region_evidence import partition
P = "data/cache/pipeline/"; J = lambda f: json.load(open(f)); R = [r for r in J(P + "A_B_lcr4.json") if partition(r["id"]) == "cal"]
for n in ("cem", "cemplus", "cemplus416", "cemplus417"):
    C = {c: J(P + f"retell_eval_B_cal_ours_{n}_lcr4{'' if c == 'real' else '@' + c}.json")["captions"] for c in ("real", "reverse", "masked")}; N = {c: {i: {x.cls for x in claims.extract(t)} for i, t in g.items()} for c, g in C.items()}
    for kind, act in (("keep", ("keep",)), ("doubt", ("replace", "remove"))):
        x = np.array([[c["cls"] in N[k][r["id"]] for k in C] for r in R for c in r["claims"] if c["kind"] != "person" and c["rec_att"].get("tau_claim") is not None and c["rec_att"]["action"] in act], float) * 100
        print(n, kind, len(x), "real/reverse/masked", x.mean(0).round(1), "reverse-real", (x[:, 1] - x[:, 0]).mean().round(1), "masked-real", (x[:, 2] - x[:, 0]).mean().round(1))
