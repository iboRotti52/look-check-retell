"""Candidate c: does the attention pattern of a word tell right from wrong beyond the eye? Candidate b: does "on a clear thing / diffuse" tell which repair works? -> signals.json

    python explore/roots/look/signals.py
"""
from base import *
import json

import eye_law as EL
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

T, D, sup = table(); R, C, rng = {}, EL.C, np.random.default_rng(415)
A = [t for t in T if t["reg"]]; y = np.array([not t["right"] for t in A]); g = np.array([t["id"] for t in A]); fold = {i: k % 5 for k, i in enumerate(rng.permutation(sorted(set(g))))}; f = np.array([fold[i] for i in g]); lo = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
rival = lambda t, k: max(v for o, v in t[k].items() if o not in (t["o"], "background"))
F = dict(eye=np.array([[lo(t["p"])] for t in A]),
         look=np.array([[t["reg"][0][1], sum(q[1] for q in t["reg"]), t["reg"][0][2], len(t["reg"]), t["entropy"] or 0, (lambda b: (b[2] - b[0]) * (b[3] - b[1]))(t["reg"][0][0])] for t in A]),      # the attention alone
         place=np.array([[lo(t["at3"][t["o"]]), lo(rival(t, "at3")), lo(t["at3"]["background"])] for t in A]),                                                             # what the region eye sees where Look points
         image=np.array([[lo(t["regmax"])] for t in A]))                                                                                                                    # the same region eye, best box of the picture: no Look


def oof(X, cap=1.):
    s = np.zeros(len(y))
    for k in range(5):
        z = StandardScaler().fit(X[f != k]); s[f == k] = LogisticRegression(C=cap, max_iter=2000).fit(z.transform(X[f != k]), y[f != k]).decision_function(z.transform(X[f == k]))
    return s


S = {n: oof(np.hstack([F[k] for k in n.split("+")])) for n in ("eye", "look", "place", "image", "eye+look", "eye+place", "eye+image", "eye+image+place", "eye+image+place+look")}
ims = np.unique(g); pos = {i: np.flatnonzero(g == i) for i in ims}; boots = [np.concatenate([pos[i] for i in rng.choice(ims, len(ims))]) for _ in range(400)]
for name, m in (("all", np.ones(len(A), bool)), ("beam", np.array([t["src"] == "beam" for t in A])), ("no person", np.array([t["o"] != "person" for t in A]))):
    auc = {n: round(roc_auc_score(y[m], s[m]), 4) for n, s in S.items()}; B = [b[m[b]] for b in boots]; gap = lambda a, b: [round(roc_auc_score(y[m], S[a][m]) - roc_auc_score(y[m], S[b][m]), 4), *np.quantile([roc_auc_score(y[q], S[a][q]) - roc_auc_score(y[q], S[b][q]) for q in B], [.025, .975]).round(4).tolist()]
    R[f"c {name}"] = dict(words=int(m.sum()), wrong=int(y[m].sum()), auc=auc, gaps={f"{a} - {b}": gap(a, b) for a, b in (("eye+look", "eye"), ("eye+place", "eye"), ("eye+image+place", "eye+image"), ("place", "image"))}); print(name, json.dumps(R[f"c {name}"], indent=1))

# what does the wrong word sit on? human boxes
def sits(t):
    h = D[t["src"], t["id"]]["human"]; named = {x["o"] for x in T if x["id"] == t["id"] and x["src"] == t["src"]}; v = iou([q[0] for q in t["reg"]], [b for *_, b in h]).max(0) if h else np.zeros(0); c = [(k, s) for (k, s, _), z in zip(h, v) if z >= .5 and k != t["o"]]
    return "sibling" if any(s == t["sup"] for _, s in c) else "other unnamed" if any(k not in named for k, _ in c) else "other named" if c else "no human box"
W = [t for t in A if not t["right"]]; R["b what wrong words sit on"] = {s: dict(collections.Counter(sits(t) for t in W if t["src"] == s)) for s in SRC}; print(R["b what wrong words sit on"])

# repairs: U of each step alone on the doubted images whose word is wrong
score, U = EL.ev(), []; PO = cache.load_json(EL.OUT / "pool_only.json")
for src in SRC:
    new = {i: v for s in EL.SHARDS["fit"] for i, v in cache.load_json(EL.OUT / f"eye_{s}{EL.TAIL[src]}.json")["doubted"].items()}; by = {(t["id"], t["o"]): t for t in A if t["src"] == src}; dr = {i: C.words(D[src, i]["draft"]) for i in new}; man = {i: coco.row(i) for i in new}
    arm = {k: C.utility(score({i: C.words(t) if t else dr[i] for i, t in ((i, v["edits"][k] if k in v["edits"] else PO[f"fit|{src}|{i}"]["pool"] if k == "pool" else v["text"][k]) for i, v in new.items())}, dr, man, metric)) for k in ("re_look", "re_else", "cut", "pool", "loop", "elsewhere")}
    U += [dict({k: float(a[n]) for k, a in arm.items()}, t=by[i, v["word"]]) for n, (i, v) in enumerate(new.items()) if (i, v["word"]) in by]
w = [u for u in U if not u["t"]["right"]]; gi = np.array([u["t"]["id"] for u in w]); kind = np.array([sits(u["t"]) for u in w]); clear = np.array([rival(u["t"], "at3") for u in w]); foc = np.array([sum(q[1] for q in u["t"]["reg"]) for u in w]); ent = np.array([-(u["t"]["entropy"] or 0) for u in w])
print("doubted wrong words", len(w)); tab = {}
for k in ("sibling", "other unnamed", "other named", "no human box"):
    m = kind == k; tab[k] = dict(n=int(m.sum()), **{a: round(float(np.mean([u[a] for u, q in zip(w, m) if q])), 1) for a in ("re_look", "re_else", "cut", "pool", "loop", "elsewhere")}); print(k, tab[k])
R["b mean U per edited caption"] = tab; d = {f"{a} - {b}": np.array([u[a] - u[b] for u in w]) for a, b in (("re_look", "pool"), ("re_look", "cut"), ("cut", "pool"), ("re_look", "re_else"))}; res = {}
ui = np.unique(gi); P = {i: np.flatnonzero(gi == i) for i in ui}; bs = [np.concatenate([P[i] for i in rng.choice(ui, len(ui))]) for _ in range(2000)]
for n, z in d.items():
    res[f"{n} | all"] = [round(float(z.mean()), 1), *np.quantile([z[b].mean() for b in bs], [.025, .975]).round(1).tolist()]; print(n, "all", res[f"{n} | all"])
    for sig, x in (("sits on an unnamed human box", np.isin(kind, ["sibling", "other unnamed"]).astype(float)), ("region eye: clear thing", (clear > np.median(clear)).astype(float)), ("attention focused", (foc > np.median(foc)).astype(float)), ("low entropy", (ent > np.median(ent)).astype(float))):
        e = lambda b: z[b][x[b] == 1].mean() - z[b][x[b] == 0].mean(); res[f"{n} | {sig}"] = [round(float(e(np.arange(len(z)))), 1), *np.quantile([e(b) for b in bs], [.025, .975]).round(1).tolist()]; print(f"{n} | {sig}", res[f"{n} | {sig}"])
R["b interaction (U points per caption, clear minus not clear)"] = res; 
q = np.array([u["loop"] - u["elsewhere"] for u in U]); gg = np.array([u["t"]["id"] for u in U]); uu = np.unique(gg); PP = {i: np.flatnonzero(gg == i) for i in uu}
R["loop - elsewhere, U per 100 captions, mean of three sources"] = [round(float(q.sum()) / 9000, 3), *np.quantile([q[np.concatenate([PP[i] for i in rng.choice(uu, len(uu))])].sum() / 9000 for _ in range(2000)], [.025, .975]).round(3).tolist()]; R["by source"] = {s: round(float(sum(u["loop"] - u["elsewhere"] for u in U if u["t"]["src"] == s)) / 3000, 3) for s in SRC}; print(R["loop - elsewhere, U per 100 captions, mean of three sources"], R["by source"])
cache.save_json(R, Path(__file__).parent / "signals.json")
