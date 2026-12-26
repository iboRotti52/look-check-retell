"""Direction B: "does this caption say something false?" taught by the stored verdicts of the blind AI judges on cocofit, read on cocodev. CPU."""
import glob
from choose import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score as auc
import thing_system as TS
setup([Eyes(f"cocofit{k}") for k in range(3)]); EY = {}
def feats(i, t):
    s = i.split("_")[0]; EY.setdefault(s, Eyes(s)); E = EY[s]; q = E.use(i, t); u = [p for _, p in q if p is not None] or [0]; rel = [math.log(max(p, 1e-4)) + IDF[w] for w, p in q if p is not None] or [0]; o = E.objects(i, t); v = E.verbs(i, t); lg = lambda p: math.log(max(p, 1e-4))
    ws = t.split(); num = [math.log(max(E.w[i][E.at[w]], 1e-4)) + IDF[w] for w in ("two", "three", "four", "several", "group", "couple", "people", "men") if w in ws and w in E.at]
    th = [float(E.t[i][E.tn[w]]) for w in ws if w in E.tn]
    return [lg(min(o.values(), default=1)), lg(min(v.values(), default=1)), lg(min(u)), np.mean([lg(p) for p in u]), min(rel), np.mean(rel), min(num, default=0), sum(p is None for _, p in q), len(ws), math.log(score(E, i, t) + .05), min(th, default=5), len(q), sorted(rel)[1] if len(rel) > 1 else 0]
X = {}
for f in glob.glob(str(ROOT / "output/judge/*/labels.json")):
    k = Path(f).parent / "key.json"
    if not k.exists(): continue
    K, J = cache.load_json(k), cache.load_json(f)
    if not isinstance(K, dict) or "items" not in K: continue
    for n, r in enumerate(K["items"]):
        if not isinstance(r, dict) or "printed" not in r or not str(r.get("id", "")).startswith(("cocofit", "cocodev")): continue
        for a, t in r["printed"].items():
            v = J.get(str(n + 1), {}).get(a)
            if v and "score" in v: X.setdefault((r["id"], norm(t)), []).append((v["score"] <= 3, v["score"], Path(f).parent.name))
rows = [(i, t, np.mean([x[0] for x in v]) >= .5, {x[2] for x in v}) for (i, t), v in X.items() if t]; fit = [r for r in rows if r[0].startswith("cocofit")]; dev = [r for r in rows if r[0].startswith("cocodev")]; print("captions with a verdict: cocofit", len(fit), "faulty", np.mean([r[2] for r in fit]).round(2), "| cocodev", len(dev), np.mean([r[2] for r in dev]).round(2))
A, y = np.array([feats(r[0], r[1]) for r in fit]), np.array([r[2] for r in fit]); Ad, yd = np.array([feats(r[0], r[1]) for r in dev]), np.array([r[2] for r in dev])
K = cache.load_json(ROOT / "output/judge/all_random/key.json")["items"]; J = cache.load_json(ROOT / "output/judge/all_random/labels.json"); D = {}
for s in ("cocodev0", "cocodev1"): D |= load(s)
R_ = [(k["id"], norm(k["LCR"]), any(J[str(n + 1)][k["letters"]["LCR"]].values())) for n, k in enumerate(K)]; Ar, yr = np.array([feats(i, t) for i, t, _ in R_]), np.array([v for *_, v in R_])
for nm, M_ in dict(logistic=make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000)), boosting=HistGradientBoostingClassifier(max_iter=80, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=20)).items():
    M_.fit(A, y); p, pr = M_.predict_proba(Ad)[:, 1], M_.predict_proba(Ar)[:, 1]; o = np.argsort(-pr); print(nm, "cocodev verdicts AUROC", round(auc(yd, p), 3), "| 200 random captions AUROC", round(auc(yr, pr), 3), "faulty among the 10/20/40 most doubted", [int(yr[o[:k]].sum()) for k in (10, 20, 40)], "of", int(yr.sum()))
    if nm == "logistic": print("  weights", dict(zip("obj verb minuse meanuse minrel meanrel number oov len score thing content rel2".split(), M_[-1].coef_[0].round(2))))
    for tag in ("ilk_ilkeler_say", "ilk_ilkeler_dev"):
        o_ = ROOT / "output/judge" / tag; KK, JJ = cache.load_json(o_ / "key.json")["items"], cache.load_json(o_ / "labels.json"); d = np.array([JJ[str(n + 1)][k["letters"]["say"]]["score"] - JJ[str(n + 1)][k["letters"]["LCR"]]["score"] for n, k in enumerate(KK)])
        P0, P1 = (M_.predict_proba(np.array([feats(k["id"], k[a]) for k in KK]))[:, 1] for a in ("LCR", "say"))
        for name, z in (("doubt of LCR", P0), ("doubt LCR - say", P0 - P1)):
            q = np.argsort(-z); print("  ", tag, name, [(k, f"{(d[q[:k]]>0).sum()}/{(d[q[:k]]<0).sum()}", round(d[q[:k]].mean(), 2)) for k in (20, 35, 50, 100)], "(fit data, optimistic)" if tag.endswith("say") else "")
