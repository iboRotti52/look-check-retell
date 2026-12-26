"""Faults in the captions that the system changed, draft and LCR, and what that means for all captions.   python read_faults.py TAG SHARE_CHANGED -> judged_<TAG>.json"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; J = HERE.parents[2] / "output/judge"; load = lambda p: json.loads(p.read_text()); tag, share = sys.argv[1], float(sys.argv[2]); K, L = load(J / tag / "key.json")["items"], load(J / f"{tag}_view/labels.json"); assert all(set(L[str(n + 1)]) == set(k["printed"]) for n, k in enumerate(K)); F = ("object", "action", "count", "attribute", "broken")
A = {a: np.array([[L[str(n + 1)][k["letters"][a]][f] > 0 for f in F] for n, k in enumerate(K)]) for a in ("B0", "LCR")}; w = np.random.default_rng(415).multinomial(len(K), np.full(len(K), 1 / len(K)), 5000) / len(K); band = lambda x, m=100.: [round(m * float(x.mean()), 1), *(m * np.quantile(w @ x, [.025, .975])).round(1).tolist()]
b, l = A["B0"].any(1).astype(float), A["LCR"].any(1).astype(float); R = dict(changed_captions=len(K), any_fault_percent=dict(B0=band(b), LCR=band(l), difference=band(l - b)), repaired=int(((b > 0) & (l == 0)).sum()), spoiled=int(((b == 0) & (l > 0)).sum()), kinds={f: [int(A[a][:, j].sum()) for a in ("B0", "LCR")] for j, f in enumerate(F)}, share_changed=share, all_captions_points=band(l - b, 100. * share), absent_object_points=band(A["LCR"][:, 0].astype(float) - A["B0"][:, 0], 100. * share))
[print(k, v) for k, v in R.items()]; (HERE / f"judged_{tag}.json").write_text(json.dumps(R, indent=1))
