"""Is the sample share measured well enough with 10 draws? (protocol, "Daha çok örnek"). CPU -> more_samples.json; new gates if adopted.

    python scripts/32_check_consistency.py --stem A_cocofit0_lcr4 --samples 100 --tag 100 --bs 4      # GPU, also cocofit1, cocofit2
    python explore/combined/more_samples.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import final_gate as G  # noqa: E402
from lcr import cache  # noqa: E402

SPLITS, BOOT = 20, 1000


def groups(hits, size):
    """Share in consecutive, disjoint groups of draws. hits: claims x draws. -> groups x claims"""
    k = hits.shape[1] // size; return hits[:, :k * size].reshape(len(hits), k, size).mean(2).T


def oof(margin, share, y, img, n, seed):
    fold, p, X = np.random.default_rng(415 + seed).integers(0, 5, n)[img], np.zeros(len(y)), np.c_[margin, share]
    for g in range(5):
        m = fold != g; p[~m] = G.predict(G.fit(X[m], y[m], np.zeros(m.sum(), int), [0]), X[~m])
    return p


def jaccard(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def main():
    G.SOURCES = ("",); T = G.load(); hits = {}
    for k in range(3):
        for i, v in cache.load_json(G.P / f"A_cocofit{k}_lcr4_cons100.json").items():
            hits.update({(i, c): h for c, h in v["hits"].items()})
    H = np.array([[int(x) for x in hits[t["id"], t["cls"]]] for t in T], float); y = np.array([t["right"] for t in T]); margin = np.array([t["margin"] for t in T])
    ids, img = np.unique([t["id"] for t in T], return_inverse=True); n = len(ids); W = np.random.default_rng(415).multinomial(n, np.full(n, 1 / n), BOOT); V, R = {}, dict(claims=len(T), wrong=int((~y).sum()), draws=H.shape[1])
    for size in (10, 50):
        F = np.array([[oof(margin, s, y, img, n, r) < .5 for r in range(SPLITS)] for s in groups(H, size)])            # groups x splits x claims
        V[size] = np.bincount(img, np.where(F, np.where(y, -1., 1.), 0.).mean((0, 1)), n); per = F.sum(2).mean(1)
        U = [100 * (np.where(f, np.where(y, -1., 1.), 0.)).sum(1).mean() / 3000 for f in F]
        R[f"S{size}"] = dict(U=float(100 * V[size].sum() / 3000), ci95=np.quantile(100 * (W @ V[size]) / 3000, [.025, .975]).round(3).tolist(), U_by_draw=np.round(U, 2).tolist(), flagged=np.round(per, 1).tolist(),
                             wrong=float((F & ~y).sum(2).mean()), right=float((F & y).sum(2).mean()),
                             jaccard=float(np.mean([jaccard(F[a, r], F[b, r]) for a, b in itertools.combinations(range(len(F)), 2) for r in range(SPLITS)])))
        print(size, R[f"S{size}"])
    d = V[50] - V[10]; R["difference"] = dict(U=float(100 * d.sum() / 3000), ci95=np.quantile(100 * (W @ d) / 3000, [.025, .975]).round(3).tolist()); print("S50 - S10", R["difference"])
    R["adopted"] = R["S50"]["jaccard"] > R["S10"]["jaccard"] and R["S50"]["U"] >= R["S10"]["U"]; print("adopted:", R["adopted"]); cache.save_json(R, HERE / "more_samples.json")
    if R["adopted"]:
        share = H[:, :50].mean(1)
        for name, feats in (("gate_clean", ["margin", "share"]), ("gate", ["margin", "share", "vqa"])):
            old = cache.load_json(HERE / f"{name}.json"); assert old["features"] == feats, old["features"]
            X = np.c_[tuple(share if f == "share" else np.array([t[f] for t in T], float) for f in feats)]
            new = dict(G.fit(X, y, np.zeros(len(y), int), [0]), features=feats, name=old["name"], data="beam", samples=50, fitted_on="cocofit, human object labels; share over 50 draws"); print(name, "old w", np.round(old["w"], 2), "new w", np.round(new["w"], 2))
            cache.save_json(new, HERE / f"{name}_s50.json")


if __name__ == "__main__":
    main()
