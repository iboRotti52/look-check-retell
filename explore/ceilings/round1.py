"""Second-pass entry, scoring and the clothing split for output/judge/bcal_s. AI judge, not human."""
import sys, json, csv; sys.path.insert(0, "explore/ceilings")
from pathlib import Path
import numpy as np, nltk
from enter import write
from lcr import claims
from lcr.metrics import cohen_kappa
D = Path("output/judge/bcal_s"); E = Path("output/judge/bcal_s_re")
RE = """000 a\n001 a u\n002 a\n003 a\n004 b\n005 b\n006 b\n007 b\n008 a u\n009 a\n010 a\n011 b\n012 a w=dress\n013 b w=bench\n014 a\n015 a\n016 a\n017 b\n018 a\n019 b\n020 b w=helmet\n021 a\n022 b\n023 b u\n024 a\n025 b\n026 a\n027 b f=a u\n028 a w=dress\n029 ab w=skateboard u"""
if not (E / "labels_AI.csv").exists(): write("bcal_s_re", "AI", RE, "labels_AI.csv")
def rd(d): return {(x["item"], x["caption"]): x for x in csv.DictReader(open(d / "labels_AI.csv"))}
A, B = rd(D), rd(E); T = {t["item"]: t["captions"] for t in json.load(open(D / "items.json"))}; U = {t["item"]: t["captions"] for t in json.load(open(E / "items.json"))}
KEY = json.load(open(D / "key.json")); F = {k["item"]: k["first"] for k in json.load(open(E / "key.json"))["key"]}
P = {q: [] for q in ("wrong object", "broken", "false_statement", "best", "unsure")}
for i, cs in U.items():
    for l, c in zip("abc", cs):
        a, b = A[F[i], "abc"[T[F[i]].index(c)]], B[i, l]; P["wrong object"].append((bool(a["wrong_words"]), bool(b["wrong_words"])))
        for q in ("broken", "false_statement", "best", "unsure"): P[q].append((a[q], b[q]))
print("SELF-AGREEMENT, 30 items"); 
for q, p in P.items(): x, y = zip(*p); print(f"  {q:16s} captions {len(p)} raw {np.mean([i==j for i,j in p]):.2f} kappa {cohen_kappa([str(v) for v in x],[str(v) for v in y]):.2f} positives {sum(str(v) in ('True','1') for v in x)}/{sum(str(v) in ('True','1') for v in y)}")
CL = set("shirt jacket sweater hat helmet dress shorts pants suit uniform costume vest skirt scarf bikini swimsuit glove boot shoe glasses goggles mask backpack bag headband bandanna".split()) - {"backpack", "bag"}
SKIP = set("top front middle background mouth hand t something school moves bathing".split())
def objs(c):
    ws = claims.words(c); g = [t for _, t in nltk.pos_tag(ws)]; o = {}
    for n, w in enumerate(ws):
        k = claims.word_class(w)
        if w in SKIP or not (k or g[n][:2] == "NN") or k == "person": continue
        if n + 1 < len(ws) and (claims.word_class(ws[n+1]) not in (None, "person")) and k is None: continue
        o[k or claims._lemma(w)] = w
    return o
old = {x["id"] for f in ("explore/ceilings/ab_key.json", "explore/ceilings/audit_key.json") for x in json.load(open(f))}
rec = {k["item"]: k["id"] in old for k in KEY["key"]}; print("items seen in an earlier audit:", sum(rec.values()), "/", len(rec))
N = ["wrong removed", "wrong added", "clothing lost", "non-clothing lost", "broken", "false", "better-worse"]
def rows(s, keep):
    X = []
    for k in KEY["key"]:
        if s not in k["sample"] or not keep(k["item"]): continue
        i, r, o = k["item"], k["shown"][KEY["ref"]], k["shown"][s]; a, b = A[i, r], A[i, o]; ca, cb = T[i]["abc".index(r)], T[i]["abc".index(o)]
        wa, wb = set(a["wrong_words"].split()), set(b["wrong_words"].split()); x, y = objs(ca), objs(cb); lost = [q for q, w in x.items() if q not in y and w not in wa]
        X.append([len(wa - wb), len(wb - wa), sum(q in CL for q in lost), sum(q not in CL for q in lost), int(b["broken"]) - int(a["broken"]), int(b["false_statement"]) - int(a["false_statement"]), int(b["best"]) - int(a["best"])])
    return np.array(X, float)
bt = lambda X: X[np.random.default_rng(415).integers(0, len(X), (4000, len(X)))].mean(1)
if __name__ == "__main__":
    print("changed", KEY["changed"], "of", KEY["n_images"], "sampled", KEY["sampled"])
    for nm, keep in (("ALL", lambda i: True), ("NOT SEEN BEFORE", lambda i: not rec[i]), ("SEEN BEFORE", lambda i: rec[i]), ("WITHOUT UNSURE", lambda i: A[i, "a"]["unsure"] == "0")):
        print("\n==", nm)
        for s in KEY["sampled"]:
            X = rows(s, keep)
            if len(X) < 2: print(s, "n", len(X)); continue
            q = np.quantile(bt(X), [.025, .975], 0); v = X[:, 6]
            print(f"{s:14s} n {len(X):3d} better {int((v>0).sum())} worse {int((v<0).sum())} tie {int((v==0).sum())} | " + "; ".join(f"{m} {int(X[:,j].sum())} ({X[:,j].mean():+.2f} [{q[0,j]:+.2f},{q[1,j]:+.2f}])" for j, m in enumerate(N)))
            if nm != "ALL": continue
            tw = [t for t in KEY["sampled"] if t.startswith(s) and t.endswith("@rand") and t != s]
            for t in tw:
                Y = rows(t, keep); r = np.random.default_rng(2); f = lambda Z: Z[r.integers(0, len(Z), (4000, len(Z)))].mean(1); d = np.quantile(f(X) - f(Y), [.025, .975], 0); m = X.mean(0) - Y.mean(0)
                print("     minus", t, "; ".join(f"{N[j]} {m[j]:+.2f} [{d[0,j]:+.2f},{d[1,j]:+.2f}]" for j in (0, 2, 3, 6)))
