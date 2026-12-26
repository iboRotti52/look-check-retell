"""Candidate d: things never named or never looked at. Candidate h: two words on the same place. -> coverage.json

    python explore/roots/look/coverage.py
d: one row per picture and COCO object that the eye believes (P >= .5), that the beam draft does not name and that has a human box; wanted = at least 3 of the 5 human captions name it.
h: pairs of COCO words of one draft whose first Look boxes are nearly the same (IoU >= .7).
"""
from base import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

T, D, sup = table(); R, rng = {}, np.random.default_rng(415); lo = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); per = collections.defaultdict(list); [per[t["src"], t["id"]].append(t) for t in T]
X, y, g, size, seen = [], [], [], [], []
for (src, i), d in D.items():
    if src != "beam":
        continue
    named = set(metric.mentions(d["draft"])); refs = [set(metric.mentions(c)) for c in d["refs"]]; Q = [q[0] for t in per[src, i] for q in t["reg"]]
    for o, p in d["eye"].items():
        B = [b for k, _, b in d["human"] if k == o]
        if o in named or o == "orange" or p < .5 or not B:
            continue
        a = [(b[2] - b[0]) * (b[3] - b[1]) for b in B]; b = B[int(np.argmax(a))]; looked = float(max(iou(Q, [b]).max(), 0)) if Q else 0.; cov = float(max((cover([q], [b])[0, 0] * min(1, max(a) / ((q[2] - q[0]) * (q[3] - q[1])) * 4) for q in Q), default=0)); w = sum(o in r for r in refs)
        X.append([lo(p), np.log(max(a)), len(B), looked, cov]); y.append(w >= 3); g.append(i); size.append(max(a)); seen.append(looked)
X, y, g, size, seen = map(np.array, (X, y, g, size, seen)); fold = {i: k % 5 for k, i in enumerate(rng.permutation(sorted(set(g))))}; f = np.array([fold[i] for i in g])


def oof(c):
    s = np.zeros(len(y))
    for k in range(5):
        z = StandardScaler().fit(X[f != k][:, c]); s[f == k] = LogisticRegression(max_iter=1000).fit(z.transform(X[f != k][:, c]), y[f != k]).decision_function(z.transform(X[f == k][:, c]))
    return s


a, b = oof([0, 1, 2]), oof([0, 1, 2, 3, 4]); ims = np.unique(g); pos = {i: np.flatnonzero(g == i) for i in ims}; bs = [np.concatenate([pos[i] for i in rng.choice(ims, len(ims))]) for _ in range(500)]
R["d"] = dict(rows=len(y), wanted=int(y.sum()), pictures_with_a_wanted_one=len(set(g[y])), large_wanted=int((y & (size > .15)).sum()), auc_eye_and_size=round(roc_auc_score(y, a), 3), auc_plus_look=round(roc_auc_score(y, b), 3), gap=[round(roc_auc_score(y, b) - roc_auc_score(y, a), 4), *np.quantile([roc_auc_score(y[q], b[q]) - roc_auc_score(y[q], a[q]) for q in bs], [.025, .975]).round(4).tolist()],
              wanted_if_looked_at=round(float(y[(seen >= .5)].mean()), 3), n_looked_at=int((seen >= .5).sum()), wanted_if_not=round(float(y[seen < .5].mean()), 3), big_wanted_if_looked_at=round(float(y[(seen >= .5) & (size > .15)].mean()), 3), big_wanted_if_not=round(float(y[(seen < .5) & (size > .15)].mean()), 3)); print("d", R["d"])
# h
for src in SRC:
    n = collections.Counter(); ex = []
    for (s, i), q in per.items():
        if s != src:
            continue
        d = D[s, i]; q = [t for t in q if t["reg"]]; same = {k for a in range(len(q)) for b in range(a) if iou([q[a]["reg"][0][0]], [q[b]["reg"][0][0]])[0, 0] >= .7 for k in (a, b)}
        for k, t in enumerate(q):
            z = "right" if t["right"] else "missed" if t["p"] >= .5 else "seen"; n[z] += 1; n[z, "same"] += k in same; z == "missed" and k in same and ex.append((t["o"], d["draft"]))
        pp = [t for t in q if t["o"] == "person"]; H = [b for k, _, b in d["human"] if k == "person"]
        if len(pp) >= 2:
            one = len(H) == 1; sm = any(iou([pp[a]["reg"][0][0]], [pp[b]["reg"][0][0]])[0, 0] >= .7 for a in range(len(pp)) for b in range(a)); n["two person words", "one human box" if one else "two or more", "same place" if sm else "different places"] += 1
    R[f"h {src}"] = {str(k): v for k, v in n.items()}; print(src, {k: f"{n[k, 'same']}/{n[k]} = {n[k, 'same'] / max(n[k], 1):.3f}" for k in ("right", "missed", "seen")}, {k: v for k, v in n.items() if isinstance(k, tuple) and len(k) == 3}); src == "beam" and [print("   ", e) for e in ex]
cache.save_json(R, Path(__file__).parent / "coverage.json")
