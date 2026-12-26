"""Decision on the learned Check (protocol, "Öğrenilmiş Check"). CPU, after train.py -> explore/learned/decision.json

    python explore/learned/learned_decide.py fit      # cocofit: ablations and the adoption rule
    python explore/learned/learned_decide.py dev      # once, only if cocofit passed
Flags are scored, not rewrites: U of removing the doubted word, at most one claim per image, P(right) < 0.5.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE.parent / "combined"), str(ROOT), str(ROOT / "scripts")]
import final_gate as G  # noqa: E402
import law  # noqa: E402
import named as N  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

D, VARIANTS, SPLITS = config.CACHE / "learned", ("signals", "hidden", "region", "all"), 20


def scores(prefix, shards):
    """{(image, source, class): {variant: logit}}"""
    Z, out = np.load(D / "scores.npz"), {}
    for k in range(shards):
        K = Z[f"{prefix}{k}|key"]; V = {v: Z[f"{prefix}{k}|{v}"] for v in VARIANTS}
        for j, (i, s, c, _) in enumerate(K):
            out[i, s, c] = {v: float(V[v][j]) for v in VARIANTS}
    return out


def platt(s, y):
    return G.fit(np.asarray(s, float)[:, None], y, np.zeros(len(y), int), [0], l2=1e-3)


def flags(T, p):
    """Index of the most doubted claim per image, where P(right) < 0.5."""
    return law.C.worst(T, p)


def value(T, todo, ids):
    at, u = {i: k for k, i in enumerate(ids)}, np.zeros(len(ids))
    for i, j in todo.items():
        u[at[i]] = -1. if T[j]["right"] else 1.
    return u


def compare(P, T, ids, tag):
    """P: {name: list of P(right) arrays, one per split of folds}."""
    U = {n: np.mean([value(T, flags(T, p), ids) for p in ps], 0) for n, ps in P.items()}; y = np.array([t["right"] for t in T]); return {n: dict(source=tag, U=float(100 * U[n].mean()), wrong=float(np.mean([sum(not T[j]["right"] for j in flags(T, p).values()) for p in ps])),
            right=float(np.mean([sum(T[j]["right"] for j in flags(T, p).values()) for p in ps])), auroc=float(G.second.auc(np.mean(ps, 0), y, np.ones(len(y))))) for n, ps in P.items()}, U


def interval(d, img):
    ids, g = np.unique(img, return_inverse=True); w = np.random.default_rng(415).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 4000)[:, g]; return [round(float(100 * d.mean()), 3), *np.quantile(100 * (w @ d) / w.sum(1), [.025, .975]).round(3).tolist()]


def fit():
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); S = scores("cocofit", 3); R, dU, img, keep = {}, {}, [], {}
    T, _, rows = N.gated("fit", metric); T = [t for t in T if (t["id"], "beam", t["cls"]) in S]; y = np.array([t["right"] for t in T]); X = np.array([[t[f] for f in G.BASE] for t in T], float); ids, g = np.unique([t["id"] for t in T], return_inverse=True); L_ = {v: np.array([S[t["id"], "beam", t["cls"]][v] for t in T]) for v in VARIANTS}
    P = {n: [] for n in ("gate", *VARIANTS)}
    for s in range(SPLITS):
        fold = np.random.default_rng(415 + s).integers(0, 5, len(ids))[g]; p = {n: np.zeros(len(y)) for n in P}
        for k in range(5):
            a, b = fold != k, fold == k; p["gate"][b] = G.predict(G.fit(X[a], y[a], np.zeros(a.sum(), int), [0]), X[b])
            for v in VARIANTS:
                p[v][b] = G.predict(platt(L_[v][a], y[a]), L_[v][b][:, None])
        [P[n].append(p[n]) for n in P]
    images = sorted(rows); R["beam"], U = compare(P, T, images, "beam"); [dU.setdefault(v, []).append(U[v] - U["gate"]) for v in VARIANTS]; img.append(images); keep = {v: platt(L_[v], y) for v in VARIANTS}
    for src in ("n1", "n2"):
        Q, q, rows = law.doubts_fit(src, metric); m = [k for k, t in enumerate(Q) if (t["id"], src, t["cls"]) in S]; Q = [Q[k] for k in m]; P = {"gate": [q[m]]} | {v: [G.predict(keep[v], np.array([[S[t["id"], src, t["cls"]][v]] for t in Q]))] for v in VARIANTS}
        R[src], U = compare(P, Q, images, src); [dU[v].append(U[v] - U["gate"]) for v in VARIANTS]; img.append(images)
    for s in R:
        for n, r in R[s].items():
            print(s, f"{n:8s}", {k: round(v, 3) for k, v in r.items() if k != "source"})
    out = dict(sources=R, difference={}); names = np.concatenate(img)
    for v in VARIANTS:
        out["difference"][v] = dict(pooled=interval(np.concatenate(dU[v]), names), beam=interval(dU[v][0], np.array(img[0]))); print(v, "- gate", out["difference"][v])
    best = "all"; d = out["difference"][best]; out["passes"] = d["pooled"][1] > 0 and d["beam"][0] >= 0; print("adoption rule on cocofit (variant fixed to 'all'):", out["passes"]); out["platt"] = keep; cache.save_json(out, HERE / "decision.json")


def dev():
    D0 = cache.load_json(HERE / "decision.json"); assert D0["passes"], "cocofit did not pass"; assert "dev" not in D0, "dev was already read"
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); gate = cache.load_json(ROOT / "explore/combined/gate_clean.json"); S = scores("cocodev", 2); R, dU, img = {}, [], []
    for src in law.SOURCES:
        Q, q, rows = law.doubts(src, metric, gate); m = [k for k, t in enumerate(Q) if (t["id"], src, t["cls"]) in S]; Q = [Q[k] for k in m]; images = sorted(rows); R[src], U = compare({"gate": [q[m]], "all": [G.predict(D0["platt"]["all"], np.array([[S[t["id"], src, t["cls"]]["all"]] for t in Q]))]}, Q, images, src)
        dU.append(U["all"] - U["gate"]); img += images; print(src, R[src])
    D0["dev"] = dict(sources=R, pooled=interval(np.concatenate(dU), np.array(img))); D0["adopted"] = D0["dev"]["pooled"][0] >= 0; print("dev pooled", D0["dev"]["pooled"], "adopted:", D0["adopted"]); cache.save_json(D0, HERE / "decision.json")


if __name__ == "__main__":
    coco.register(); dict(fit=fit, dev=dev)[sys.argv[1]]()
