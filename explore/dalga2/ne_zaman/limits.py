"""What holds the fault detector back: number of verdicts, selection of the judged captions, or the signals? CPU."""
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score as auc
from readings import *
T = cache.load_json(HERE / "tmp/table.json"); NAMES = "obj verb minuse meanuse minrel meanrel number oov len score thing content rel2".split()
X = np.array([r["x"] for r in T]); ids = np.array([r["id"] for r in T]); fit = np.char.startswith(ids, "cocofit"); y = np.array([np.mean([q["y"] for q in r["r"]]) >= .5 for r in T]); judged = np.array([any(q["judge"] != "form" for q in r["r"]) for r in T])
form = [next((q for q in r["r"] if q["tag"] == "all_random"), None) for r in T]; rand = np.array([f is not None and "LCR" in f["arms"] for f in form]); yr = np.array([bool(f and f["y"]) for f in form]); cens = np.array([any(q["tag"] == "census" for q in r["r"]) for r in T]); rnd = np.random.default_rng(415)
LOG = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=3000)); HGB = lambda: HistGradientBoostingClassifier(max_iter=80, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=20)
def ci(yy, p, g):
    U = np.unique(g); at = {u: np.flatnonzero(g == u) for u in U}; B = []
    for _ in range(1000):
        ix = np.concatenate([at[u] for u in rnd.choice(U, len(U))]); 
        if 0 < yy[ix].sum() < len(ix): B.append(auc(yy[ix], p[ix]))
    return np.quantile(B, [.025, .975]).round(3)
if __name__ == "__main__":
    print("captions", len(T), "cocofit", fit.sum(), "random LCR", rand.sum(), "faulty", yr[rand].mean().round(3))
    F, D = fit & judged & ~cens, ~fit & judged
    for nm, M in (("logistic", LOG), ("boosting", HGB)):
        m = M().fit(X[F], y[F]); p = m.predict_proba(X)[:, 1]; print(nm, "cocodev verdicts", round(auc(y[D], p[D]), 3), "| random", round(auc(yr[rand], p[rand]), 3), ci(yr[rand], p[rand], ids[rand]), "| census (120 random cocofit, pictures left out)", end=" ")
        h = F & ~np.isin(ids, ids[cens]); print(round(auc(y[cens], M().fit(X[h], y[h]).predict_proba(X[cens])[:, 1]), 3))
    print("\nLearning curve (logistic / boosting), pictures of cocofit -> random captions and all cocodev verdicts, mean of 10 draws")
    U = np.unique(ids[F])
    for n in (30, 60, 120, 250, 500, len(U)):
        S = []
        for s in range(10 if n < len(U) else 1):
            tr = F & np.isin(ids, np.random.default_rng(s).choice(U, n, False)); S.append([f(M().fit(X[tr], y[tr]).predict_proba(X)[:, 1]) for M in (LOG, HGB) for f in (lambda p: auc(yr[rand], p[rand]), lambda p: auc(y[D], p[D]))] + [tr.sum()])
        S = np.mean(S, 0); print(f"  {n:4d} pictures {S[4]:5.0f} captions: random {S[0]:.3f} / {S[2]:.3f}   dev verdicts {S[1]:.3f} / {S[3]:.3f}")
    print("\nSelection: cocodev verdicts by origin of the caption (trained on cocofit, logistic)"); p = LOG().fit(X[F], y[F]).predict_proba(X)[:, 1]
    G = dict(draft=("B0", "draft"), repaired=("LCR", "system", "say", "loop", "today", "order", "trained", "retold", "cascade", "primary", "own", "tell", "rerank"))
    for nm, A in G.items(): z = D & np.array([any(a in A for q in r["r"] for a in q["arms"]) for r in T]); print(f"  {nm:9s} n {z.sum():4d} faulty {y[z].mean():.2f} AUROC {auc(y[z], p[z]):.3f}")
    for tag in sorted({q["tag"] for r in T for q in r["r"]}):
        z = np.array([any(q["tag"] == tag for q in r["r"]) for r in T]) & D
        if z.sum() > 60: print(f"  {tag:18s} n {z.sum():4d} faulty {y[z].mean():.2f} AUROC {auc(y[z], p[z]):.3f}")
    same = [(a, b) for i in np.unique(ids[D]) for a in np.flatnonzero(D & (ids == i)) for b in np.flatnonzero(D & (ids == i)) if y[a] and not y[b]]; print("  within one picture: the faulty caption gets the higher doubt in", round(np.mean([p[a] > p[b] for a, b in same]), 3), "of", len(same), "pairs")
    print("\nBy kind of fault, 200 random captions after LCR (this kind against captions without any fault)"); clean = rand & ~yr
    for k in KINDS: z = rand & np.array([bool(f and f["kinds"][k]) for f in form]); print(f"  {k:9s} n {z.sum():2d} AUROC {auc(np.r_[np.ones(z.sum()), np.zeros(clean.sum())], np.r_[p[z], p[clean]]):.2f}   best single signal {max((abs(auc(np.r_[np.ones(z.sum()), np.zeros(clean.sum())], np.r_[X[z, j], X[clean, j]]) - .5) + .5, n) for j, n in enumerate(NAMES))}")
    o = np.argsort(-p[rand]); print("\nrandom captions, faulty among the k most doubted", {k: int(yr[rand][o[:k]].sum()) for k in (10, 20, 30, 40, 60, 100, int(rand.sum()))})
    print("reach of these signals even when trained on the target itself: 10 x 5-fold on the 200 random captions", np.mean([auc(yr[rand], __import__("sklearn.model_selection", fromlist=["x"]).cross_val_predict(LOG(), X[rand], yr[rand], cv=__import__("sklearn.model_selection", fromlist=["x"]).KFold(5, shuffle=True, random_state=s), method="predict_proba")[:, 1]) for s in range(10)]).round(3))
