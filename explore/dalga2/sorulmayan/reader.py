"""The whole-caption reader: "would a careful person call this caption faulty?" Six numbers of the two stored eyes, logistic, teacher = blind AI verdicts of cocofit. CPU.
    python reader.py fit      # -> reader.json (weights, cut = 90th percentile of the cocofit LCR captions, no label), and the choice between judged captions of one picture, out of fold"""
from read import *
import lcr_rows as R
NAMES = "obj verb minuse meanuse minrel meanrel number oov len score thing content rel2".split(); SIX = ["obj", "verb", "meanuse", "score", "oov", "len"]; COL = [NAMES.index(n) for n in SIX]; F_ = HERE / "reader.json"
x6 = lambda i, t: [feats(i, t, False)[c] for c in COL]


class Reader:
    def __init__(self):
        z = L(F_); self.m, self.s, self.w, self.b, self.cut = np.array(z["mean"]), np.array(z["scale"]), np.array(z["weight"]), z["bias"], z["cut"]

    def p(self, i, t):
        return float(1 / (1 + math.exp(-(((np.array(x6(i, t)) - self.m) / self.s) @ self.w + self.b))))


def fit():
    from sklearn.model_selection import GroupKFold
    V = verdicts("cocofit"); A, y, g, s = np.array([x6(i, t) for i, t, _ in V]), np.array([v <= 3 for *_, v in V]), np.array([i for i, *_ in V]), np.array([v for *_, v in V]); mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000)); m = mk().fit(A, y)
    cache.save_json(dict(inputs=SIX, mean=m[0].mean_.tolist(), scale=m[0].scale_.tolist(), weight=m[1].coef_[0].tolist(), bias=float(m[1].intercept_[0]), cut=1.), F_); r = Reader(); C = {}
    for k in range(3): C |= {i: norm(t) for i, t in R.rows(f"cocofit{k}")["system"].items()}
    p = np.array([r.p(i, t) for i, t in C.items()]); z = L(F_); z["cut"] = float(np.quantile(p, .9)); z["verdicts"] = len(V); cache.save_json(z, F_); print(z); print("cocofit LCR captions, predicted fault: quantiles", np.quantile(p, [.1, .25, .5, .75, .9, .95]).round(2))
    q = np.zeros(len(y))
    for a, b in GroupKFold(10).split(A, y, g): q[b] = mk().fit(A[a], y[a]).predict_proba(A[b])[:, 1]
    fitv = np.array([score(eyes(i), i, t) for i, t, _ in V]); D = {n: [] for n in ("lowest fault", "best fit", "both", "random", "oracle")}; bl = []
    for i in np.unique(g):
        k = np.flatnonzero(g == i)
        if len(k) < 2: continue
        w = k[np.argmax(q[k])]; o = k[k != w]          # the most doubted judged caption of the picture is replaced by one of the others
        for n, v in {"lowest fault": -q[o], "best fit": fitv[o], "both": np.log(fitv[o] + .05) - q[o] * 2, "oracle": s[o]}.items(): D[n].append(s[o[np.argmax(v)]] - s[w])
        D["random"].append(s[o].mean() - s[w])
    print("choice among judged captions, gain over the most doubted one:", {n: (round(np.mean(v), 3), f"{sum(np.array(v) > 0)}/{sum(np.array(v) < 0)}") for n, v in D.items()})


if __name__ == "__main__": setup([Eyes(f"cocofit{k}") for k in range(3)]); fit()
