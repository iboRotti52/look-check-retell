"""Which inputs does the whole-caption reader need? Grouped cross-validation on cocofit verdicts only. CPU."""
from read import *
from sklearn.model_selection import GroupKFold
N_ = "obj verb minuse meanuse minrel meanrel number oov len score thing content rel2".split(); setup([Eyes(f"cocofit{k}") for k in range(3)]); F = verdicts("cocofit"); A, y, g = np.array([feats(i, t, False) for i, t, _ in F]), np.array([v <= 3 for *_, v in F]), np.array([i for i, *_ in F]); top = lambda y, p: y[np.argsort(-p)[:len(y) // 10]].mean()
def cv(cols):
    p = np.zeros(len(y))
    for a, b in GroupKFold(10).split(A, y, g): p[b] = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000)).fit(A[a][:, cols], y[a]).predict_proba(A[b][:, cols])[:, 1]
    return p
for name, q in dict(all=N_, no_thing=[n for n in N_ if n != "thing"], one_score=["score"], score_oov=["score", "oov", "len"], word_eye_only=["minuse", "meanuse", "minrel", "meanrel", "oov", "len", "score", "content"], four=["obj", "score", "oov", "len"], five=["obj", "meanuse", "score", "oov", "len"], six=["obj", "verb", "meanuse", "score", "oov", "len"]).items():
    p = cv([N_.index(n) for n in q]); print(f"{name:14s} AUROC {auc(y, p):.3f} faulty in the top tenth {top(y, p):.2f} (base {y.mean():.2f})", flush=True)
