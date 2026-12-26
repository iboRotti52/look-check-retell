"""The pair gate on the 76 Flickr8k captions that wait for Astra, frozen BEFORE their labels exist (BEKLENTI.md). CPU.
    python gate_flickr.py freeze      # refuses if labels.json exists -> gate_flickr.json: predicted gain of every caption
    python gate_flickr.py read        # after `bash explore/learned/astra_judge.sh ilk_ilkeler_flickr`
The signal of the third eye is left out: it was never run on Flickr8k."""
import sys
import pairs as PP
from pairs import *
TAG, OUT = "ilk_ilkeler_flickr", HERE / "gate_flickr.json"; KEEP = [j for j in range(13) if j != 10]
def freeze():
    if (J / TAG / "labels.json").exists(): raise SystemExit("labels exist: too late to freeze")
    import math, pool, choose
    src = (ROOT / "explore/genel/ilk_ilkeler/fault_eye.py").read_text(); L = ROOT / "output/reh_exam/data/cache/learned"
    choose.setup([choose.Eyes(f"cocofit{k}") for k in range(3)]); E = object.__new__(choose.Eyes); z = np.load(L / "rival/doubted_validation.npz"); E.w = {str(i): 1 / (1 + np.exp(-v.astype(float))) for i, v in zip(z["ids"], z["logits"])}; E.at = {str(n): k for k, n in enumerate(z["names"])}
    z = np.load(L / "tag_validation.npz"); E.o = {str(i): dict(zip(map(str, z["names"]), map(float, v))) for i, v in zip(z["ids"], z["logits"])}; E.t, E.tn = {}, {}
    ns = dict(vars(choose)); ns.update(EY=dict(validation=E), math=math, np=np); exec(src[src.index("def feats"):src.index("X = {}")].replace("EY.setdefault(s, Eyes(s))", "None"), ns); feats = lambda i, t: np.array(ns["feats"](i, t), float)[KEEP]
    x, P, _ = data(); x = {k: v[KEEP] for k, v in x.items()}; X = np.array([f(x, i, a, b) for i, _, a, b, _ in P]); d = np.array([p[4] for p in P], float); ids = np.array([p[0] for p in P]); m, al = train(X, d, ids)
    g = folds(ids, 10, 416); of = dict(zip(ids, g)); M = {k: train(X[g != k], d[g != k], ids[g != k])[0] for k in range(10)}; Q = list(targets()); s = np.array([M[of[i]](f(x, i, a, b)[None])[0] for _, i, a, b, *_ in Q]); dd = np.array([q[4] for q in Q]); print("without the third eye, COCO held out: gate", f"{(dd[s>0]>0).sum()}/{(dd[s>0]<0).sum()}", "refused", f"{(dd[s<=0]>0).sum()}/{(dd[s<=0]<0).sum()}")
    K = cache.load_json(J / TAG / "key.json")["items"]; R = []
    for n, k in enumerate(K): a, b = norm(k["LCR"]), norm(k["say"]); u, v = feats(k["id"], a), feats(k["id"], b); R.append(dict(n=n + 1, key=k["key"], gain=round(float(m(np.r_[v - u, u][None])[0]), 3)))
    cache.save_json(dict(ridge=al, items=R), OUT); print(len(R), "captions, gate says yes to", sum(r["gain"] > 0 for r in R))
def read():
    K, L, G = cache.load_json(J / TAG / "key.json")["items"], cache.load_json(J / TAG / "labels.json"), cache.load_json(OUT)["items"]; d = np.array([L[str(n + 1)][k["letters"]["say"]]["score"] - L[str(n + 1)][k["letters"]["LCR"]]["score"] for n, k in enumerate(K)], float); assert [k["key"] for k in K] == [r["key"] for r in G]; c = np.array([r["gain"] > 0 for r in G]); I = [k["id"] for k in K]
    for nm, z in (("always say", c | True), ("gate", c), ("refused", ~c)): print(f"{nm:12s} better {(d[z]>0).sum()} worse {(d[z]<0).sum()} tie {(d[z]==0).sum()} mean {d[z].mean():+.2f}")
    v = np.where(c, 0, -d); print("gate minus always, per picture", round(float(v.mean()), 3), boot(v, I))
if __name__ == "__main__": dict(freeze=freeze, read=read)[sys.argv[1]]()
