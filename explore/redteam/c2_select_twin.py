"""scripts/58: (a) S-arb+rep needs no control; (b) the twin gate cannot bind when U > 0 and most claims are right."""
import sys, runpy; sys.path[:0] = [".", "scripts"]
import numpy as np
S = runpy.run_path("scripts/58_select_retell.py", run_name="x")
def m(n, remh, remr, cider=1.0):
    a = np.zeros((n, 11)); a[:, 0] = cider; a[:remh, 7] = 1; a[remh:remh + remr, 8] = 1; a[:remh + remr, 6] = 1; return a
n = 2000
per = {"B0": m(n, 0, 0), "S-arb": m(n, 10, 8), "S-arb@rand": m(n, 14, 4), "S-arb+rep": m(n, 11, 8), "LCR-Aplus": m(n, 12, 9), "LCR-R": m(n, 20, 5)}
t, best = S["select"](per); print({k: (round(v["U"], 2), v["eligible"]) for k, v in t.items()}, "choice", best)
