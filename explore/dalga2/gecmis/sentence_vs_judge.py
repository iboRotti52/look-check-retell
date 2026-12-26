"""Re-test D: does the stored SigLIP 2 similarity of two captions of a picture agree with the blind judge? cocofit. CPU -> sentence_vs_judge.json"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; L = lambda f: json.load(open(f)); norm = lambda t: " ".join(re.findall(r"[a-z0-9']+", t.lower().replace("t - shirt", "tshirt").replace("t-shirt", "tshirt")))
S = {i: {norm(t): v for t, v in d.items()} for i, d in L(ROOT / "explore/combined/out/sentence_fit.json").items()}
LP = {}
for f in ("edit_lp_fit.json",):
    d = L(ROOT / "explore/combined/out" / f); print(f, type(d), json.dumps(d)[:300])
for f in glob.glob(str(ROOT / "explore/combined/out/eye_cocofit*.json")):
    for i, v in L(f)["doubted"].items():
        for t, p in (v.get("pool") or {}).items() if isinstance(v.get("pool"), dict) else (): LP.setdefault(i, {})[norm(t)] = p
for f in glob.glob(str(ROOT / "explore/combined/out/sys_cocofit*.json")):
    for i, v in L(f)["doubted"].items():
        for t, p in (v.get("pool") or {}).items() if isinstance(v.get("pool"), dict) else (): LP.setdefault(i, {})[norm(t)] = p
        for t, p in (v.get("lp") or {}).items() if isinstance(v.get("lp"), dict) else (): LP.setdefault(i, {})[norm(t)] = p
P = {}
for f in sorted(glob.glob(str(ROOT / "output/judge/*/key.json"))):
    K = L(f); lab = Path(f).parent / "labels.json"
    if not (isinstance(K, dict) and "items" in K and lab.exists()): continue
    Y = L(lab)
    for n, k in enumerate(K["items"]):
        i = str(k.get("id", "")); y = Y.get(str(n + 1)) or {}
        if i not in S or not k.get("printed"): continue
        c = [(norm(t), y[a]["score"]) for a, t in k["printed"].items() if a in y and "score" in y[a]]
        for x in range(len(c)):
            for z in range(x):
                a, b = c[x], c[z]
                if a[0] == b[0] or a[1] == b[1]: continue
                if a[1] < b[1]: a, b = b, a
                P.setdefault((i, a[0], b[0]), []).append((Path(f).parent.name, a[1] - b[1]))
have = [(i, a, b) for i, a, b in P if a in S[i] and b in S[i]]; print(len(P), "judged unequal pairs on pictures with scores;", len(have), "with both captions scored; pictures", len({i for i, *_ in have}))
def agree(q, g):
    v = np.array([float(g[i][a] > g[i][b]) for i, a, b in q]); im = np.array([i for i, *_ in q]); u = np.unique(im); at = {i: np.flatnonzero(im == i) for i in u}; r = np.random.default_rng(415); return v, [round(float(v.mean()), 3), np.quantile([v[np.concatenate([at[i] for i in r.choice(u, len(u))])].mean() for _ in range(2000)], [.025, .975]).round(3).tolist(), len(q), len(u)]
R = {}; _, R["SigLIP 2, all"] = agree(have, S); both = [(i, a, b) for i, a, b in have if a in LP.get(i, {}) and b in LP.get(i, {})]; print(len(both), "pairs with the captioner's score too")
if both:
    v, R["SigLIP 2, same pairs"] = agree(both, S); w, R["captioner, same pairs"] = agree(both, LP); im = np.array([i for i, *_ in both]); u = np.unique(im); at = {i: np.flatnonzero(im == i) for i in u}; r = np.random.default_rng(415); d = v - w; R["difference"] = [round(float(d.mean()), 3), np.quantile([d[np.concatenate([at[i] for i in r.choice(u, len(u))])].mean() for _ in range(2000)], [.025, .975]).round(3).tolist()]
big = [q for q in have if max(d for _, d in P[q]) >= 2]; _, R["SigLIP 2, clear verdicts (2 points or more)"] = agree(big, S)
R["shorter is preferred"] = agree(have, {i: {t: -len(t.split()) for t in d} for i, d in S.items()})[1]
for k, v in R.items(): print(k, v)
json.dump(R, open(HERE / "sentence_vs_judge.json", "w"), indent=1)
