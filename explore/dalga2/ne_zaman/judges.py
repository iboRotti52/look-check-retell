"""How far do the judges agree about 'this caption has a fault', and what is the best AUROC any detector could reach? CPU."""
from collections import defaultdict
from itertools import combinations
from scipy.stats import beta as Beta
from sklearn.metrics import roc_auc_score as auc
from readings import *
R = readings(); by = defaultdict(list); rng = np.random.default_rng(415)
for r in R: by[r["id"], r["t"]].append(r)
P = defaultdict(list)
for k, v in by.items():
    for a, b in combinations(v, 2):
        if a["tag"] != b["tag"]: P[" / ".join(sorted((a["judge"], b["judge"])))].append((k[0], a, b) if a["judge"] <= b["judge"] else (k[0], b, a))
def kappa(a, b): po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()); return (po - pe) / (1 - pe)
def ceiling(pi, cov):
    """best AUROC against ONE reading if the detector knew p(fault | caption) exactly; p ~ Beta with this mean and variance"""
    s = pi * (1 - pi) / cov - 1; g = (np.arange(4000) + .5) / 4000; p = Beta.ppf(g, pi * s, (1 - pi) * s); w1, w0 = p / p.sum(), (1 - p) / (1 - p).sum(); return float((w1 * (np.cumsum(w0) - w0 / 2)).sum())
for name, q in P.items():
    ids = sorted({x[0] for x in q}); at = defaultdict(list); [at[x[0]].append(n) for n, x in enumerate(q)]; ya, yb = (np.array([x[j]["y"] for x in q]) for j in (1, 2))
    def stat(ix): a, b = ya[ix], yb[ix]; pi = (a.mean() + b.mean()) / 2; cov = max(1e-4, (a & b).mean() - a.mean() * b.mean()); return kappa(a, b), cov, pi
    k, cov, pi = stat(np.arange(len(q))); B = [stat(np.concatenate([at[ids[j]] for j in rng.integers(0, len(ids), len(ids))])) for _ in range(500)]; ci = np.quantile([x[0] for x in B], [.025, .975]).round(2)
    print(f"{name:16s} pairs {len(q):4d} pictures {len(ids):4d} faulty {ya.mean():.2f}/{yb.mean():.2f} same {np.mean(ya==yb):.2f} kappa {k:.2f} {ci} ceiling AUROC {ceiling(pi, cov):.3f} {np.quantile([ceiling(x[2], x[1]) for x in B], [.025, .975]).round(3)}", end=" ")
    if all(x[1]["score"] for x in q): print("first's score -> second's verdict", round(auc(yb, [-x[1]["score"] for x in q]), 3), end=" ")
    if all(x[2]["score"] for x in q): print("second's score -> first's verdict", round(auc(ya, [-x[2]["score"] for x in q]), 3), end="")
    print()
    if "form" in name:
        for a in ("LCR", "B0"): z = [x for x in q if a in x[2]["arms"] + x[1]["arms"]]; print("    ", a, len(z))
# share of faulty captions is lower in random captions: same reliability (sensitivity / specificity, two-class model) moved to prevalence .19
for name in P:
    q = P[name]; ya, yb = (np.array([x[j]["y"] for x in q]) for j in (1, 2)); pi, rho = (ya.mean() + yb.mean()) / 2, kappa(ya, yb)
    print(name, "ceiling moved to 19 % faulty, same kappa:", round(ceiling(.19, rho * .19 * .81), 3), " kappa .5:", round(ceiling(.19, .5 * .19 * .81), 3))
