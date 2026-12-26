"""Does the matcher see the faults of random captions? AUROC and precision among the most doubted, by kind; combination fitted on cocofit verdicts only. CPU, stored files. -> read.json"""
import glob, json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/genel/ilk_ilkeler")]
from choose import *  # noqa: F403  (Eyes, setup, score, IDF, norm, load, metric, cache, coco, M)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
HERE = Path(__file__).resolve().parent; J = ROOT / "output/judge"; L = cache.load_json; Z = L(HERE / "tmp/itm.json"); OUT = {}; KINDS = ("any", "object", "action", "count", "attribute", "broken"); lg = lambda p: math.log(max(p, 1e-4)); EY = {}


def auc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float); a, b = s[y], s[~y]; return float((a[:, None] > b).mean() + .5 * (a[:, None] == b).mean()) if len(a) and len(b) else math.nan


def boot(y, s, g=None, n=2000):
    y, s = np.asarray(y, bool), np.asarray(s, float); r = np.random.default_rng(415); v = [auc(y[k], s[k]) for k in r.integers(0, len(y), (n, len(y)))]; return [round(auc(y, s), 3), *np.nanquantile(v, [.025, .975]).round(3).tolist()]


def show(name, y, s, kinds=None, ks=(10, 20, 40)):
    y = np.asarray(y, bool); s = np.asarray(s, float); o = np.argsort(-s, kind="stable"); r = dict(auc=boot(y, s), top={k: int(y[o[:k]].sum()) for k in ks if k <= len(y)}, n=len(y), faulty=int(y.sum())); r["kinds"] = {k: round(auc(v, s), 2) for k, v in (kinds or {}).items() if sum(v) > 2}; OUT[name] = r; print(f"{name:46s} AUROC {r['auc'][0]:.3f} [{r['auc'][1]:.2f}; {r['auc'][2]:.2f}]  faulty in top {r['top']} of {r['faulty']}/{len(y)}  {r['kinds']}", flush=True)


def random_set(tag, arm):
    K, Y = L(J / tag / "key.json")["items"], L(J / tag / "labels.json"); return [(k["id"], norm(k[arm]), dict(Y[str(n + 1)][k["letters"][arm]]), norm(k["B0"]) != norm(k["LCR"])) for n, k in enumerate(K)]


def eyes(i):
    s = i.split("_")[0]; return EY.setdefault(s, Eyes(s)) if s not in EY else EY[s]


def human(i, t):
    """the five human captions of this picture as the only witness: idf-weighted share of the caption's content words that a person used"""
    H = [set(re.findall(r"[a-z]+", c.lower())) for c in coco.row(i)["captions"]]; st = lambda w: w[:-1] if len(w) > 3 and w.endswith("s") else w; H = [{st(w) for w in h} for h in H]; q = [w for w, _ in eyes(i).use(i, t)]; a = np.array([IDF.get(w, IDF[None]) for w in q]); u = np.array([np.mean([st(w) in h for h in H]) for w in q]); return -float((a * u).sum() / a.sum()) if len(q) else 0.


def feats(i, t, itm=True):
    E = eyes(i); q = E.use(i, t); u = [p for _, p in q if p is not None] or [0]; rel = [lg(p) + IDF[w] for w, p in q if p is not None] or [0]; o, v = E.objects(i, t), E.verbs(i, t); ws = t.split(); num = [lg(E.w[i][E.at[w]]) + IDF[w] for w in ("two", "three", "four", "several", "group", "couple", "people", "men") if w in ws and w in E.at]; th = [float(E.t[i][E.tn[w]]) for w in ws if w in E.tn]
    x = [lg(min(o.values(), default=1)), lg(min(v.values(), default=1)), lg(min(u)), np.mean([lg(p) for p in u]), min(rel), np.mean(rel), min(num, default=0), sum(p is None for _, p in q), len(ws), math.log(score(E, i, t) + .05), min(th, default=5), len(q), sorted(rel)[1] if len(rel) > 1 else 0]; return x + ([Z[i][t]] if itm else [])


def verdicts(prefix):
    X = {}
    for f in sorted(glob.glob(str(J / "*/labels.json"))):
        k = Path(f).parent / "key.json"
        if not k.exists(): continue
        K, Y = L(k), L(f)
        if not isinstance(K, dict) or "items" not in K: continue
        for n, r in enumerate(K["items"]):
            if isinstance(r, dict) and str(r.get("id", "")).startswith(prefix):
                for a, t in (r.get("printed") or {}).items():
                    v = Y.get(str(n + 1), {}).get(a)
                    if v and "score" in v and norm(t): X.setdefault((r["id"], norm(t)), []).append(v["score"])
    return [(i, t, float(np.mean(v))) for (i, t), v in X.items()]


if __name__ == "__main__":
    setup([Eyes(f"cocofit{k}") for k in range(3)]); has = lambda i, t: t in Z.get(i, {})
    print("== matcher alone and contrasts, 200 random COCO captions")
    S = {}
    for s in ("cocodev0", "cocodev1"): S |= load(s)
    own, every = ("beam", "s1", "s2", "n1", "n2"), ("beam", "s1", "s2", "n1", "n2", "git", "vitgpt2", "blipl", "blip2")
    for arm in ("B0", "LCR"):
        R = random_set("all_random", arm); y = [any(f.values()) for _, _, f, _ in R]; kd = {k: [bool(f[k]) for _, _, f, _ in R] for k in KINDS[1:]}; z = np.array([Z[i][t] for i, t, *_ in R])
        best = lambda i, t, G: max(Z[i][S[i][g]] for g in G if g in S[i]); mean = lambda i, t, G: np.mean([Z[i][S[i][g]] for g in G if g in S[i]])
        show(f"{arm} itm", y, -z, kd); show(f"{arm} best own alternative - itm", y, [best(i, t, own) - Z[i][t] for i, t, *_ in R], kd); show(f"{arm} mean own alternative - itm", y, [mean(i, t, own) - Z[i][t] for i, t, *_ in R], kd); show(f"{arm} best of all captioners - itm", y, [best(i, t, every) - Z[i][t] for i, t, *_ in R], kd)
        show(f"{arm} word eye (stored score)", y, [-score(eyes(i), i, t) for i, t, *_ in R], kd); show(f"{arm} five human captions (teacher)", y, [human(i, t) for i, t, *_ in R], kd)
    print("== Flickr8k validation, matcher alone")
    for arm in ("B0", "LCR"):
        R = [r for r in random_set("flickr_olcum", arm) if has(*r[:2])]
        for nm, Q in (("all 200", R), ("not changed by LCR (random)", [r for r in R if not r[3]])): show(f"flickr {arm} itm, {nm}", [any(f.values()) for _, _, f, _ in Q], [-Z[i][t] for i, t, *_ in Q], {k: [bool(f[k]) for _, _, f, _ in Q] for k in KINDS[1:]})
    print("== combination, fitted on cocofit verdicts (score <= 3 = faulty)")
    F = [r for r in verdicts("cocofit") if has(*r[:2])]; V = [r for r in verdicts("cocodev") if has(*r[:2])]; print(len(F), "fit captions,", len(V), "dev captions read by the matcher")
    if len(F) > 500:
        for nm, itm in (("stored eyes", False), ("stored eyes + itm", True)):
            A, y = np.array([feats(i, t, itm) for i, t, _ in F]), np.array([v <= 3 for *_, v in F]); m = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000)).fit(A, y); P = lambda Q: m.predict_proba(np.array([feats(i, t, itm) for i, t, *_ in Q]))[:, 1]
            if len(V): show(f"{nm}: cocodev verdicts", [v <= 3 for *_, v in V], P(V), ks=(100, 200))
            for arm in ("B0", "LCR"): R = random_set("all_random", arm); show(f"{nm}: {arm} random", [any(f.values()) for _, _, f, _ in R], P(R), {k: [bool(f[k]) for _, _, f, _ in R] for k in KINDS[1:]})
            print("   weights", dict(zip("obj verb minuse meanuse minrel meanrel number oov len score thing content rel2 itm".split(), m[-1].coef_[0].round(2).tolist())))
    json.dump(OUT, open(HERE / "read.json", "w"), indent=1)
