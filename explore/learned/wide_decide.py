"""Decisions on the wide Check (protocol, "geniş Check"). CPU, after u_train.py.

    python explore/learned/wide_decide.py listed       # question 1: does the wide score improve the gate on listed words? cocofit beam, out of fold
    python explore/learned/wide_decide.py outside      # question 2: gate of people and words outside the list -> wide_gate.json, explore/combined/out/wide_jobs.json
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(HERE.parent / "evidence"), str(ROOT), str(ROOT / "scripts")]
import gatekeeper as K  # noqa: E402
import law  # noqa: E402
from human_gate import coco_object  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

G, N, C, D, SPLITS = law.G, law.N, law.C, config.CACHE / "learned", 20


def rows_of(prefix, shards):
    """{(image, source, object): dict(score, share, person, listed)}"""
    Z, out = np.load(D / "u_scores.npz"), {}
    for k in range(shards):
        for (i, s, o, _), v, x in zip(Z[f"u_{prefix}{k}|key"], Z[f"u_{prefix}{k}|all"], Z[f"u_{prefix}{k}|scalars"]):
            out[i, s, o] = dict(score=float(v), share=float(x[2]), person=bool(x[9]), listed=bool(x[10]))
    return out


def oof(X, y, img, seed):
    ids, g = np.unique(img, return_inverse=True); fold, p = np.random.default_rng(415 + seed).integers(0, 5, len(ids))[g], np.zeros(len(y))
    for k in range(5):
        m = fold != k; p[~m] = G.predict(G.fit(X[m], y[m], np.zeros(m.sum(), int), [0]), X[~m])
    return p


def auc_gap(a, b, y, img, n=2000):
    f = lambda p, w: G.second.auc(p, y, w); ids, g = np.unique(img, return_inverse=True); rng = np.random.default_rng(415); d = [f(b, w) - f(a, w) for w in (np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[g].astype(float) for _ in range(n))]; one = np.ones(len(y)); return [round(float(f(b, one) - f(a, one)), 4), *np.quantile(d, [.025, .975]).round(4).tolist()]


def listed():
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); W = rows_of("cocofit", 3); T, _, rows = N.gated("fit", metric)
    for k in range(3):
        K.add_learned([t for t in T if t["id"].startswith(f"cocofit{k}_")], f"cocofit{k}")
    T = [dict(t, wide=W[key]["score"]) for t in T for key in [(t["id"], "beam", coco_object(rows[t["id"]]["draft"], dict(cls=t["cls"]), metric))] if key in W and not np.isnan(t["learned"])]; y = np.array([t["right"] for t in T]); img = [t["id"] for t in T]; X = lambda *f: np.array([[t[k] for k in f] for t in T], float); P = {n: np.mean([oof(X(*f), y, img, s) for s in range(SPLITS)], 0) for n, f in dict(clean=("margin", "share"), stack=("margin", "share", "learned"), stack2=("margin", "share", "wide")).items()}
    R = dict(claims=len(y), wrong=int((~y).sum()), auroc={n: float(G.second.auc(p, y, np.ones(len(y)))) for n, p in P.items()}, flags={n: [sum(not T[j]["right"] for j in C.worst(T, p).values()), sum(T[j]["right"] for j in C.worst(T, p).values())] for n, p in P.items()}, gain=auc_gap(P["stack"], P["stack2"], y, img)); R["go on"] = R["gain"][0] > 0; print(R); cache.save_json(R, HERE / "wide_listed.json"); cache.save_json(dict(G.fit(X("margin", "share", "wide"), y, np.zeros(len(y), int), [0]), features=["margin", "share", "wide"], samples=50, name="stack2"), HERE / "gate_stack2.json")


def outside():
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); jobs, R = [], {}; gate = None
    for split, prefix, shards, sources in (("fit", "cocofit", 3, ("beam", "n1", "n2")), ("dev", "cocodev", 2, ("beam", "git", "n1", "n2"))):
        W = rows_of(prefix, shards); share, own = {}, {}
        for s in law.shards(split):
            own |= {r["id"]: r["draft"] for r in cache.load_json(law.P / f"A_{s}_lcr4.json")}; f = law.P / f"A_{s}_lcr4_cons100.json"
            share |= {i: {c: sum(map(int, h[:50])) / 50 for c, h in v["hits"].items()} for i, v in cache.load_json(f).items()} if f.exists() else {i: v["sample"] for i, v in cache.load_json(N.DRAWS50 / f"A_{s}_lcr4_cons.json").items()}
        for src in sources:
            rows = {r["id"]: r for s in law.shards(split) for r in cache.load_json(law.P / f"A_{s}{law.SUFFIX[src]}_lcr4.json")}; truth = lambda i: metric.ground_truth(coco.row(i)["objects"], coco.row(i)["captions"]); have = {(t["id"], coco_object(rows[t["id"]]["draft"], dict(cls=t["cls"]), metric)) for t in (N.gated("fit", metric)[0] if (split, src) == ("fit", "beam") else law.doubts_fit(src, metric)[0] if split == "fit" else law.doubts(src, metric, K.gate("clean"))[0])}; T = [dict(v, id=i, obj=o, right=o in truth(i)) for (i, s, o), v in W.items() if s == src and (i, o) not in have]; y = np.array([t["right"] for t in T]); X = np.array([[t["score"], t["share"]] for t in T])
            if gate is None:
                gate = dict(G.fit(X, y, np.zeros(len(y), int), [0]), features=["wide", "share"], name="outside", fitted_on="cocofit beam: people and COCO words outside our list"); cache.save_json(gate, HERE / "wide_gate.json"); p = np.mean([oof(X, y, [t["id"] for t in T], s) for s in range(SPLITS)], 0)
            else:
                p = G.predict(gate, X)
            todo = C.worst(T, p); kind = np.array(["person" if t["person"] else "off" for t in T]); R[f"{split}|{src}"] = {k: dict(claims=int((kind == k).sum()), wrong=int((~y & (kind == k)).sum()), auroc=float(G.second.auc(p[kind == k], y[kind == k], np.ones((kind == k).sum()))), doubted=[sum(not y[j] and kind[j] == k for j in todo.values()), sum(bool(y[j]) and kind[j] == k for j in todo.values())]) for k in ("person", "off") if (~y & (kind == k)).any()}; print(split, src, R[f"{split}|{src}"])
            jobs += [dict(key=f"{split}|{src}|{i}|{T[j]['obj']}", id=i, draft=rows[i]["draft"], word=T[j]["obj"], own=own[i], share=share[i], p=float(p[j]), right=bool(y[j])) for i, j in todo.items()]
    cache.save_json(jobs, law.OUT / "wide_jobs.json"); cache.save_json(R, HERE / "wide_outside.json"); print(len(jobs), "claims to edit")


if __name__ == "__main__":
    coco.register(); dict(listed=listed, outside=outside)[sys.argv[1]]()
