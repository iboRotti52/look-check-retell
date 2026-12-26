"""Small pilots on the 2,800 cocofit images outside the exam, teacher: the five human captions. CPU, seconds.

    python explore/roots/eylem_sayi/learn.py       # -> learn.json, number_scores.json (used by rule.py)
numbers: boxes of one class -> which number word people write (1, 2, 3 or more); inputs: eye boxes (what the system has) or human boxes (limit).
actions: 80 object logits of the eye -> which verb people write; read as presence, as presence over the usual rate, and against rival verbs of the same picture.
"""
import warnings
from collections import Counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

import signals as S
import words as W
from lcr import cache, coco, config
warnings.filterwarnings("ignore")
area = lambda q: max((q[2] - q[0]) * (q[3] - q[1]), 1e-6)


def features(q, person):
    """Of [(score, box)]: how many at several scores and sizes, the sizes relative to the largest, where the largest stand."""
    a = np.array([area(b) for _, b in q]); s = np.array([p for p, _ in q]); f = [float(person), len(q)]
    for t in (.3, .6, .9, .97):
        big = a[s >= t]; f += [len(big), *[int((big >= r * big.max()).sum()) if len(big) else 0 for r in (.15, .3, .6)]]
    k = np.argsort(-a * s)[:5]; top = np.zeros((5, 4)); top[:len(k)] = [[s[j], a[j], a[j] / a[k[0]], abs((q[j][1][0] + q[j][1][2]) / 2 - .5)] for j in k]; return f + top.ravel().tolist()


def number_data(ids, B, m):
    """One row per human mention with a stated number: features of the class boxes, bucket 0/1/2 (one, two, three or more)."""
    X, Y, G, C = [], [], [], []
    for i in ids:
        for t in coco.row(i)["captions"]:
            for c, v in W.counts(t, m).items():
                if B[i].get(c) and not (v[1] and v[0] == 2):                       # a bare plural only says "more than one": left out
                    X.append(features(B[i][c], c == "person")); Y.append(min(v[0], 3) - 1); G.append(i); C.append(c)
    return np.array(X), np.array(Y), G, C


def stated(p, v):
    """Probability of the number a caption states, from (one, two, three or more)."""
    return p[1] + p[2] if v[1] and v[0] == 2 else p[min(v[0], 3) - 1]


def main():
    coco.register(); m = W.chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); E = [e for e in cache.load_json(S.HERE_JSON)["items"] if e["label"] != "unclear"]; exam = {e["image"] for e in cache.load_json(S.HERE_JSON)["items"]}; ids = [f"cocofit{k}_{n:04d}" for k in range(3) for n in range(1000)]; fit = [i for i in ids if i not in exam]; R = {}
    N = [e for e in E if e["kind"] == "count" and e["cls"]]; V = [W.counts(e["caption"], m)[e["cls"]] for e in N]; y = np.array([e["label"] == "right" for e in N]); img = [e["image"] for e in N]
    H, _ = S.boxes(ids); size = {i: (coco.row(i)["width"], coco.row(i)["height"]) for i in ids}; H = {i: {c: [(1., [b[0] / size[i][0], b[1] / size[i][1], (b[0] + b[2]) / size[i][0], (b[1] + b[3]) / size[i][1]]) for b in q] for c, q in v.items()} for i, v in H.items()}; keep = {}
    for name, B in (("eye boxes", S.detected(ids)), ("human boxes", H)):
        X, Y, _, _ = number_data(fit, B, m); g = HistGradientBoostingClassifier(max_iter=150, learning_rate=.06, max_leaf_nodes=12, min_samples_leaf=30, random_state=0).fit(X, Y); P = [g.predict_proba([features(B[e["image"]][e["cls"]], e["cls"] == "person")])[0] if B[e["image"]].get(e["cls"]) else None for e in N]; s = np.array([np.nan if p is None else stated(p, v) for p, v in zip(P, V)]); rival = np.array([np.nan if p is None else np.log((stated(p, v) + .01) / (max(1 - stated(p, v), 0) + .01)) for p, v in zip(P, V)])
        print(name, len(Y), "human mentions", np.bincount(Y)); S.show(f"numbers learned from {name}: P(stated)", s, y, img, R)
        for t in (.1, .2, .3, .5):
            S.flag(f"numbers, {name}: P(stated) < {t}", np.nan_to_num(s, nan=1) < t, y, R)
        keep[name] = {e["sheet"]: None if p is None else p.round(4).tolist() for e, p in zip(N, P)}
    cache.save_json(keep, S.HERE_JSON.parent / "number_scores.json")
    print("== verbs from 80 objects"); T = {}
    for k in range(3):
        z = np.load(config.CACHE / f"learned/tag_cocofit{k}.npz"); T |= dict(zip(z["ids"].tolist(), z["logits"]))
    verbs = {i: Counter(v for t in coco.row(i)["captions"] for v in {a["lemma"] for a in W.actions(t)}) for i in ids}; total = Counter(v for i in fit for v in verbs[i]); vocab = [v for v, n in total.most_common() if n >= 25]; X = np.array([T[i] for i in fit]); mu, sd = X.mean(0), X.std(0); X = (X - mu) / sd; A = [e for e in E if e["kind"] == "action"]; y = np.array([e["label"] == "right" for e in A]); img = [e["image"] for e in A]; Z = (np.array([T[i] for i in img]) - mu) / sd; Q, base = {}, {}
    for v in vocab:
        w = np.array([verbs[i][v] / 5 for i in fit]); g = LogisticRegression(C=.01, max_iter=300).fit(np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))], sample_weight=np.r_[w, 1 - w] + 1e-9); Q[v] = g.predict_proba(Z)[:, 1]; base[v] = w.mean()
    M = np.array([Q[v] for v in vocab]); lem = [W.lemma(e["word"]) for e in A]; known = np.array([v in Q for v in lem]); print(len(vocab), "verbs; exam verbs known", known.mean().round(2)); logit = lambda p: np.log(p / (1 - p)); pick = lambda f: [f(n, v) if v in Q else np.nan for n, v in enumerate(lem)]; not_kin = {v: [k for k, u in enumerate(vocab) if u not in S.kin(v)] for v in set(lem)}
    S.show("verb from objects: presence", pick(lambda n, v: Q[v][n]), y, img, R); S.show("verb from objects: presence over its usual rate", pick(lambda n, v: logit(Q[v][n]) - logit(base[v])), y, img, R); S.show("verb from objects: against the best rival verb", pick(lambda n, v: logit(Q[v][n]) - logit(M[not_kin[v], n].max())), y, img, R); cache.save_json(R, S.HERE_JSON.parent / "learn.json")


if __name__ == "__main__":
    main()
