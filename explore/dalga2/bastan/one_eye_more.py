"""After Q1 failed (.968, bar .975), once, said to be after the fact: (a) an object whose name the eye does not know is not asked; (b) one offset per object, shrunk, from the eye's own mean share on cocofit (no label). CPU"""
from one_eye import *
q = claims_(); E = [One(s) for s in SPL[:3]]; know = set(E[0].names); mean = {o: lg(np.mean([e.share(i, o) for e in E for i in list(e.x)[::10]])) for o in know}
def test(name, f, r_):
    fit = [r for r in r_ if r["g"] == "cocofit"]; X = np.array([f(r) for r in fit]); X = np.c_[X, np.ones(len(X))]; y = np.array([not r["wrong"] for r in fit], float)
    from sklearn.linear_model import LogisticRegression as LR
    m = LR(C=1e4, max_iter=5000).fit(X[:, :-1], y)
    for g in ("cocodev", "cocodev-git"):
        r = [x for x in r_ if x["g"] == g]; w = np.array([x["wrong"] for x in r]); p = m.predict_proba(np.array([f(x) for x in r]))[:, 1]; print(f"{name:32s} {g:12s} claims {len(r)} AUROC {auc(w, -p):.4f} doubted {int((p < .5).sum())} wrong {int(w[p < .5].sum())} of {int(w.sum())}")
k = [r for r in q if r["o"] in know]
test("share", lambda r: [r["one"]], k); test("share + mean share of the object", lambda r: [r["one"], mean[r["o"]]], k); test("object eye, same claims", lambda r: [r["two"]], k); test("both eyes", lambda r: [r["one"], r["two"]], k)
