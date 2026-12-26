"""The gate with the learned score as a third input (protocol, "Tek ek deneme"). cocofit, CPU -> stack.json"""
import numpy as np

import learned_decide as D
from lcr import cache, chair, coco

G, N, law, HERE = D.G, D.N, D.law, D.HERE


def main():
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); S = D.scores("cocofit", 3); T, _, rows = N.gated("fit", metric); T = [t for t in T if (t["id"], "beam", t["cls"]) in S]; y = np.array([t["right"] for t in T]); ids, g = np.unique([t["id"] for t in T], return_inverse=True)
    A = np.array([[t[f] for f in G.BASE] for t in T], float); B = np.c_[A, [S[t["id"], "beam", t["cls"]]["all"] for t in T]]; P = {"gate": [], "stack": []}; R, dU, img = {}, [], []
    for s in range(D.SPLITS):
        fold = np.random.default_rng(415 + s).integers(0, 5, len(ids))[g]
        for n, X in (("gate", A), ("stack", B)):
            p = np.zeros(len(y))
            for k in range(5):
                m = fold != k; p[~m] = G.predict(G.fit(X[m], y[m], np.zeros(m.sum(), int), [0]), X[~m])
            P[n].append(p)
    images = sorted(rows); R["beam"], U = D.compare(P, T, images, "beam"); dU.append(U["stack"] - U["gate"]); img.append(images); full = G.fit(B, y, np.zeros(len(y), int), [0]); print("weights", np.round(full["w"], 2))
    for src in ("n1", "n2"):
        Q, q, rows = law.doubts_fit(src, metric); m = [k for k, t in enumerate(Q) if (t["id"], src, t["cls"]) in S]; Q = [Q[k] for k in m]; X = np.array([[*(t[f] for f in G.BASE), S[t["id"], src, t["cls"]]["all"]] for t in Q], float)
        R[src], U = D.compare({"gate": [q[m]], "stack": [G.predict(full, X)]}, Q, images, src); dU.append(U["stack"] - U["gate"]); img.append(images)
    for s in R:
        for n, r in R[s].items():
            print(s, f"{n:6s}", {k: round(v, 3) for k, v in r.items() if k != "source"})
    d = dict(pooled=D.interval(np.concatenate(dU), np.concatenate(img)), beam=D.interval(dU[0], np.array(img[0]))); ok = d["pooled"][1] > 0 and d["beam"][0] >= 0; print("stack - gate", d, "adopted for dev:", ok); cache.save_json(dict(sources=R, difference=d, passes=ok, gate=full), HERE / "stack.json")


if __name__ == "__main__":
    main()
