"""Direction B: do the stored eyes see which captions the blind reader (Astra) found faulty? 200 random cocodev images, both captions. CPU."""
from choose import *
from sklearn.metrics import roc_auc_score as auc
S = ["cocodev0", "cocodev1"]; eyes = {s: Eyes(s) for s in S}; setup([Eyes("cocofit0")]); K = cache.load_json(ROOT / "output/judge/all_random/key.json")["items"]; J = cache.load_json(ROOT / "output/judge/all_random/labels.json"); rows = []
for n, k in enumerate(K):
    i = k["id"]; E = eyes[i.split("_")[0]]
    for arm in ("LCR", "B0"):
        t = norm(k[arm]); f = J[str(n + 1)][k["letters"][arm]]; q = E.use(i, t); o, v = E.objects(i, t), E.verbs(i, t)
        rel = [math.log(max(p, 1e-4)) + IDF[w] for w, p in q if p is not None]
        num = [E.w[i][E.at[w]] for w in ("two", "three", "several", "group") if w in t.split()]
        rows.append(dict(arm=arm, i=i, t=t, f=f, any=any(f.values()), obj=min(o.values(), default=1), verb=min(v.values(), default=1), minuse=min([p or 0 for _, p in q], default=1), meanuse=np.mean([p or 0 for _, p in q]) if q else 0, minrel=min(rel, default=0), meanrel=np.mean(rel) if rel else 0, score=score(E, i, t), number=min(num, default=1), oov=-sum(p is None for _, p in q), short=-len(t.split())))
for arm in ("LCR", "B0"):
    r = [x for x in rows if x["arm"] == arm]; y = {"any": [x["any"] for x in r]} | {a: [x["f"][a] for x in r] for a in ("object", "action", "count")}
    for g in ("obj", "verb", "minuse", "meanuse", "minrel", "meanrel", "score", "number", "oov", "short"):
        print(arm, f"{g:8s}", {a: round(auc(v, [-x[g] for x in r]), 2) for a, v in y.items()})
r = sorted([x for x in rows if x["arm"] == "LCR"], key=lambda x: x["score"]); print("lowest 40 by score: faulty", sum(x["any"] for x in r[:40]), "highest 40:", sum(x["any"] for x in r[-40:]))
for x in r:
    if x["any"]: print([a for a, v in x["f"].items() if v], x["t"], "| score", round(x["score"], 2), "verb", round(x["verb"], 2), "obj", round(x["obj"], 2), [(w, None if p is None else round(p, 2)) for w, p in eyes[x["i"].split("_")[0]].use(x["i"], x["t"])])
