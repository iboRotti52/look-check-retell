"""Would more judged captions make the whole-caption question better? The stored eyes as input, blind verdicts of cocofit as teacher, 300 ... 2,759 captions. CPU. -> curve.json"""
from read import *
from sklearn.ensemble import HistGradientBoostingClassifier
setup([Eyes(f"cocofit{k}") for k in range(3)]); F, V = verdicts("cocofit"), verdicts("cocodev"); A, y = np.array([feats(i, t, False) for i, t, _ in F]), np.array([v <= 3 for *_, v in F]); B, yb = np.array([feats(i, t, False) for i, t, _ in V]), np.array([v <= 3 for *_, v in V]); g = np.array([i for i, *_ in F]); R = {a: random_set("all_random", a) for a in ("B0", "LCR")}; X = {a: (np.array([feats(i, t, False) for i, t, *_ in q]), np.array([any(f.values()) for *_, f, _ in q])) for a, q in R.items()}
u = np.unique(g); out = {}
for name, mk in dict(logistic=lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000)), boosting=lambda: HistGradientBoostingClassifier(max_iter=80, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=20)).items():
    for frac in (.1, .25, .5, 1.):
        r = []
        for s in range(5 if frac < 1 else 1):
            m = np.isin(g, np.random.default_rng(s).permutation(u)[:int(frac * len(u))]); M_ = mk().fit(A[m], y[m]); p = M_.predict_proba(B)[:, 1]; q = {a: M_.predict_proba(x)[:, 1] for a, (x, _) in X.items()}; r.append([m.sum(), auc(yb, p), auc(X["B0"][1], q["B0"]), auc(X["LCR"][1], q["LCR"]), X["LCR"][1][np.argsort(-q["LCR"])[:20]].mean(), X["B0"][1][np.argsort(-q["B0"])[:20]].mean()])
        r = np.mean(r, 0).round(3).tolist(); out[f"{name} {frac}"] = r; print(f"{name:9s} {r[0]:6.0f} verdicts | cocodev verdicts AUROC {r[1]:.3f} | random: draft {r[2]:.3f}, after LCR {r[3]:.3f} | precision in the top 20 of 200: after LCR {r[4]:.2f}, draft {r[5]:.2f}", flush=True)
json.dump(out, open(HERE / "curve.json", "w"), indent=1)
