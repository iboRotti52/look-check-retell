"""D, second reading: the same pairs, but only where Check has nothing to say (both captions believed), and against the rule "say". cocofit. -> pairs.json"""
import glob, json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path.insert(0, str(ROOT / "explore/genel/ilk_ilkeler"))
import say as SAY  # noqa: E402
from pool import Eyes, B, L as LD, metric, norm, W, spelling, M, cache  # noqa: E402
IDF = cache.load_json(ROOT / "explore/genel/ilk_ilkeler/say_idf.json"); J = lambda f: json.load(open(f)); OUT = ROOT / "explore/combined/out"; WORDS = spelling.lexicon()
E = {}
def eyes(i):
    s = i.split("_")[0]
    if s not in E: E[s] = Eyes(s)
    return E[s]
def say(i, t):
    e = eyes(i); return math.log(SAY.fit(t, {n: float(e.w[i][k]) for n, k in e.at.items() if n[0] != "?"}, IDF) + .05)
def believed(i, t):
    e = eyes(i); return all(p >= .5 for p in e.objects(i, t).values()) and all(p >= .2 for p in e.verbs(i, t).values()) and spelling.broken(t, WORDS) is None
def verdicts(prefix):
    """{(image, better, worse): [(round, points, both without an absent object)]}"""
    P = {}
    for f in sorted(glob.glob(str(ROOT / "output/judge/*/key.json"))):
        K = J(f); lab = Path(f).parent / "labels.json"
        if not (isinstance(K, dict) and "items" in K and lab.exists()): continue
        Y = J(lab)
        for n, k in enumerate(K["items"]):
            i = str(k.get("id", "")) if isinstance(k, dict) else ""; y = Y.get(str(n + 1)) or {}
            if not i.startswith(prefix) or not k.get("printed"): continue
            c = [(norm(t), y[a]) for a, t in k["printed"].items() if a in y and "score" in y[a]]
            for x in range(len(c)):
                for z in range(x):
                    a, b = c[x], c[z]
                    if a[0] == b[0] or a[1]["score"] == b[1]["score"]: continue
                    if a[1]["score"] < b[1]["score"]: a, b = b, a
                    P.setdefault((i, a[0], b[0]), []).append((Path(f).parent.name, a[1]["score"] - b[1]["score"], not (a[1].get("absent") or b[1].get("absent"))))
    return {k: v for k, v in P.items() if (k[0], k[2], k[1]) not in P}
def agree(v, im, w=None):
    v = np.asarray(v, float); u = np.unique(im); at = {i: np.flatnonzero(np.asarray(im) == i) for i in u}; r = np.random.default_rng(415); return [round(float(v.mean()), 3), np.quantile([v[np.concatenate([at[i] for i in r.choice(u, len(u))])].mean() for _ in range(2000)], [.025, .975]).round(3).tolist(), len(v), len(u)]
def lps(files):
    LP = {}
    for f in files:
        for i, v in J(f)["doubted"].items():
            for q in (v.get("pool"), v.get("lp")):
                if isinstance(q, dict): LP.setdefault(i, {}).update({norm(t): p for t, p in q.items()})
    return LP
def table(P, S, LP):
    R = {}; have = [(k, v) for k, v in P.items() if k[1] in S.get(k[0], {}) and k[2] in S[k[0]]]
    for name, f in {"all": lambda k, v: 1, "Check believes both": lambda k, v: believed(k[0], k[1]) and believed(k[0], k[2]), "Check believes both, judge sees no absent object": lambda k, v: all(x[2] for x in v) and believed(k[0], k[1]) and believed(k[0], k[2])}.items():
        q = [k for k, v in have if f(k, v)]; im = [k[0] for k in q]
        if len(q) < 10: continue
        s = np.array([S[i][a] - S[i][b] for i, a, b in q]); y = np.array([say(i, a) - say(i, b) for i, a, b in q]); l = np.array([LP[i][a] - LP[i][b] if a in LP.get(i, {}) and b in LP.get(i, {}) else np.nan for i, a, b in q]); n = ~np.isnan(l); ln = np.array([len(b.split()) - len(a.split()) for _, a, b in q]); im = np.array(im)
        R[name] = {"SigLIP 2": agree(s > 0, im), "word eye": agree(y > 0, im), "SigLIP 2 minus word eye": agree((s > 0) * 1. - (y > 0), im), "shorter": agree((ln > 0) + .5 * (ln == 0), im)}
        if n.sum() > 10: R[name] |= {"with log-prob: captioner": agree(l[n] > 0, im[n]), "with log-prob: SigLIP 2": agree(s[n] > 0, im[n]), "with log-prob: say (eye + captioner)": agree(y[n] + l[n] > 0, im[n]), "with log-prob: SigLIP 2 minus say": agree((s[n] > 0) * 1. - (y[n] + l[n] > 0), im[n]), **{f"with log-prob: say + {w} x SigLIP 2": agree(y[n] + l[n] + w * s[n] > 0, im[n]) for w in (5, 10, 20, 40)}}
        print(name); [print("   ", k, v) for k, v in R[name].items()]
    return R
if __name__ == "__main__":
    S = {i: {norm(t): v for t, v in d.items()} for i, d in J(OUT / "sentence_fit.json").items()}
    R = table(verdicts("cocofit"), S, lps(sorted(glob.glob(str(OUT / "eye_cocofit*.json")) + glob.glob(str(OUT / "sys_cocofit*.json"))))); json.dump(R, open(HERE / "pairs.json", "w"), indent=1)
