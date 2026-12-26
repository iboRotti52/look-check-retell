"""Is the other caption better, and by how much? Ridge on pairs of captions of one picture, nested cross-validation by picture. CPU.   -> pairs.json"""
from collections import defaultdict
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from readings import *
ALPHA = (3, 30, 300, 3000)
def data():
    T = cache.load_json(HERE / "tmp/table.json"); x = {(r["id"], r["t"]): np.array(r["x"]) for r in T}; G = defaultdict(list)
    for r in T:
        for q in r["r"]:
            if q["score"]: G[q["tag"], r["id"]].append((r["t"], q["score"], q["arms"]))
    P = [(i, tag, a, b, sb - sa) for (tag, i), v in G.items() for a, sa, _ in v for b, sb, _ in v if a != b]
    return x, P, T
def f(x, i, a, b): return np.r_[x[i, b] - x[i, a], x[i, a]]
def fit(X, d, w, alpha):
    s = X.std(0) + 1e-9; m = Ridge(alpha=alpha).fit(X / s, d, sample_weight=w); return lambda Z: m.predict(Z / s)
def folds(ids, k, seed): U = np.unique(ids); r = np.random.default_rng(seed).permutation(len(U)) % k; g = dict(zip(U, r)); return np.array([g[i] for i in ids])
def train(X, d, ids, seed=0):
    """ridge strength by an inner 5-fold over pictures; every picture has the same weight"""
    n = defaultdict(int); [n.__setitem__(i, n[i] + 1) for i in ids]; w = np.array([1 / n[i] for i in ids]); w /= w.mean(); g = folds(ids, 5, seed); E = {a: sum(float((w[g == k] * (d[g == k] - fit(X[g != k], d[g != k], w[g != k], a)(X[g == k])) ** 2).sum()) for k in range(5)) for a in ALPHA}; a = min(E, key=E.get); return fit(X, d, w, a), a
def boot(v, ids, rng=np.random.default_rng(415)):
    at = defaultdict(list); [at[i].append(n) for n, i in enumerate(ids)]; U = list(at); return np.quantile([np.mean(v[np.concatenate([at[U[j]] for j in rng.integers(0, len(U), len(U))])]) for _ in range(4000)], [.025, .975]).round(2).tolist()
def targets(new="say", tags=("ilk_ilkeler_say", "ilk_ilkeler_dev", "ilk_ilkeler_doubt"), old="LCR"):
    for tag in tags:
        K, L = cache.load_json(J / tag / "key.json")["items"], cache.load_json(J / tag / "labels.json")
        for n, k in enumerate(K):
            a, b = norm(k[old]), norm(k[new]); o, w = L[str(n + 1)][k["letters"][old]], L[str(n + 1)][k["letters"][new]]
            if a != b: yield tag, k["id"], a, b, w["score"] - o["score"], (w["absent"] | w["broken"]) - (o["absent"] | o["broken"])
if __name__ == "__main__":
    x, P, T = data(); X = np.array([f(x, i, a, b) for i, _, a, b, _ in P]); d = np.array([p[4] for p in P], float); ids = np.array([p[0] for p in P]); g = folds(ids, 10, 416); of = dict(zip(ids, g)); print(len(P), "ordered pairs,", len(of), "pictures")
    tx, ty, tid = np.array([r["x"] for r in T]), np.array([np.mean([q["y"] for q in r["r"]]) >= .5 for r in T]), np.array([r["id"] for r in T]); M = {}; A = {}
    out = np.zeros(len(P))
    for k in range(10):
        M[k], al = train(X[g != k], d[g != k], ids[g != k]); out[g == k] = M[k](X[g == k]); te = np.array([of.get(i, -1) != k for i in tid]); A[k] = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=3000)).fit(tx[te], ty[te]); print("fold", k, "ridge", al, end="; ")
    s = d != 0; print("\nheld-out pairs: right direction", round(float((np.sign(out[s]) == np.sign(d[s])).mean()), 3), "correlation", round(float(np.corrcoef(out, d)[0, 1]), 3))
    R = {}
    for name, kw in dict(say={}, rewrite=dict(new="LCR", old="B0", tags=("supheci_rand",)), lcr=dict(new="LCR", old="B0", tags=("final_beam", "final_git"))).items():
        Q = list(targets(**kw))
        for tag in dict.fromkeys(q[0] for q in Q):
            q = [z for z in Q if z[0] == tag]; I = [z[1] for z in q]; dd = np.array([z[4] for z in q], float); ff = np.array([z[5] for z in q], float); gain = np.array([M[of[i]](f(x, i, a, b)[None])[0] for _, i, a, b, *_ in q]); pa, pb = (np.array([A[of[z[1]]].predict_proba(x[z[1], z[c]][None])[0, 1] for z in q]) for c in (2, 3))
            print(f"\n{tag} ({name}), {len(q)} pairs; correlation of the prediction with the judge's points: pair {np.corrcoef(gain, dd)[0,1]:.2f}, doubt of the present caption {np.corrcoef(pa, dd)[0,1]:.2f}, difference of doubts {np.corrcoef(pa - pb, dd)[0,1]:.2f}")
            n = int((gain > 0).sum()); top = lambda z: np.argsort(np.argsort(-z)) < n
            for nm, c in (("always", np.ones(len(q), bool)), ("pair: gain > 0", gain > 0), ("doubt of old, same number", top(pa)), ("difference of doubts, same n", top(pa - pb)), ("pair: gain > .5", gain > .5)):
                v = np.where(c, dd, 0); R[f"{tag}|{nm}"] = r = dict(changed=int(c.sum()), better=int((v > 0).sum()), worse=int((v < 0).sum()), mean_per_picture=round(float(v.mean()), 3), ci95=boot(v, I), against_always=[round(float((v - dd).mean()), 3), *boot(v - dd, I)], absent_or_broken=int(ff[c].sum())); print(f"  {nm:30s}", r)
    cache.save_json(R, HERE / "pairs.json")
