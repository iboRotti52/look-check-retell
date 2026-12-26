"""Does the look-alike contrast at Look's place improve the gate? (protocol, "Rakip farkı sinyali"). CPU -> gate_rival.json

    python explore/combined/rival_gate.py            # stage 1 on cocofit; stage 2 (dev, once) only if stage 1 passes
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import final_gate as G  # noqa: E402
import analyse as second  # noqa: E402
from lcr import cache, chair, coco, rivals  # noqa: E402
from lcr.vocab import CLASSES  # noqa: E402


def table(stems):
    coco.register(); metric, T = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), []
    for s in stems:
        z = np.load(G.P / f"{s}_second.npz"); at = {(i, c): v for i, c, v in zip(z["ids"], z["cls"], z["look"])}; js = lambda n: cache.load_json(G.P / f"{s}{n}.json")
        for t in second.table(js(""), js("_capsig"), {i: v["sample"] for i, v in js("_cons").items()}, coco.row, metric, dict(z), None, CLASSES):
            T.append(dict(t, scores=at[t["id"], t["cls"]]))
    return T


def arrays(T, centre, fill=None):
    d = np.array([rivals.difference(t["scores"], t["cls"], centre) for t in T]); fill = float(np.nanmean(d)) if fill is None else fill
    return np.c_[np.array([[t[f] for f in G.BASE] for t in T], float), np.where(np.isfinite(d), d, fill)], np.array([t["right"] for t in T]), fill


def boot(v, n, W):
    return dict(U=float(100 * v.sum() / n), se=float((100 * (W @ v) / n).std()), ci95=np.quantile(100 * (W @ v) / n, [.025, .975]).round(3).tolist())


def main():
    fit = [f"A_cocofit{k}_lcr4" for k in range(3)]; T = table(fit); centre = np.concatenate([np.load(G.P / f"{s}_second.npz")["ctrl"] for s in fit]).mean(0)
    X, y, fill = arrays(T, centre); ids, img = np.unique([t["id"] for t in T], return_inverse=True); src = np.zeros(len(y), int)
    W = np.random.default_rng(415).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 1000); cols = dict(belief=[0, 1], rival=[0, 1, 2]); V, R = {}, dict(cocofit={})
    for n, c in cols.items():
        p = np.zeros((20, len(y)))
        for s in range(20):
            fold = np.random.default_rng(415 + s).integers(0, 5, len(ids))[img]
            for g in range(5):
                m = fold != g; p[s, ~m] = G.predict(G.fit(X[m][:, c], y[m], src[m], [0]), X[~m][:, c])
        V[n] = np.bincount(img, np.where(p < .5, np.where(y, -1., 1.), 0.).mean(0), len(ids))
        R["cocofit"][n] = dict(boot(V[n], 3000, W), wrong=float(((p < .5) & ~y).sum(1).mean()), right=float(((p < .5) & y).sum(1).mean()), auroc=second.auc(p.mean(0), y, np.ones(len(y))))
        print(n, R["cocofit"][n])
    R["cocofit"]["difference"] = boot(V["rival"] - V["belief"], 3000, W); print("difference", R["cocofit"]["difference"])
    a, b = R["cocofit"]["rival"], R["cocofit"]["belief"]; ok = a["U"] - a["se"] > b["U"]; print("stage 1:", ok)
    gates = {n: G.fit(X[:, c], y, src, [0]) for n, c in cols.items()}; print("weights", gates["rival"]["w"])
    if ok:
        D = table([f"A_cocodev{k}_lcr4" for k in range(2)]); Xd, yd, _ = arrays(D, centre, fill); u, im = np.unique([t["id"] for t in D], return_inverse=True)
        Wd = np.random.default_rng(415).multinomial(len(u), np.full(len(u), 1 / len(u)), 1000); R["dev"] = {}; Vd = {}
        for n, c in cols.items():
            f = G.predict(gates[n], Xd[:, c]) < .5; Vd[n] = np.bincount(im, np.where(f, np.where(yd, -1., 1.), 0.), len(u))
            R["dev"][n] = dict(boot(Vd[n], 2000, Wd), wrong=int((f & ~yd).sum()), right=int((f & yd).sum())); print("dev", n, R["dev"][n])
        R["dev"]["difference"] = boot(Vd["rival"] - Vd["belief"], 2000, Wd); print("dev difference", R["dev"]["difference"])
        ok = R["dev"]["rival"]["U"] >= R["dev"]["belief"]["U"] and R["dev"]["rival"]["wrong"] >= R["dev"]["belief"]["wrong"]
    R["adopted"] = bool(ok); print("adopted:", ok)
    cache.save_json(dict(gates["rival"], features=[*G.BASE, "rival"], name="belief+rival", data="beam", centre=centre.tolist(), fill=fill, report=R), HERE / "gate_rival.json")


if __name__ == "__main__":
    main()
