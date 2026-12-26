"""Does Look's place help Check? The same gate with the detector's score over the whole image, at Look's place, elsewhere, or both. cocofit, out of fold. CPU -> look_in_check.json"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import final_gate as G  # noqa: E402
import named as N  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

P, SPLITS = config.CACHE / "pipeline", 20


def main():
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); T, _, rows = N.gated("fit", metric); C = {(i, c["cls"]): c["rec_att"] for i, r in rows.items() for c in r["claims"]}; y = np.array([t["right"] for t in T]); ids, img = np.unique([t["id"] for t in T], return_inverse=True)
    rec = [C[t["id"], t["cls"]] for t in T]; F = dict(image=np.array([r["s_image_veto"] - r["tau_claim"] for r in rec]), look=np.array([r["s_claim"] - r["tau_claim"] for r in rec]), share=np.array([t["share"] for t in T])); assert np.allclose(F["image"], [t["margin"] for t in T]); F["gap"] = F["image"] - F["look"]
    print("claims", len(y), "wrong", int((~y).sum()), "| Look's place holds the image's best score:", round(float((F["gap"] < 1e-6).mean()), 3), "| right", round(float((F["gap"][y] < 1e-6).mean()), 3), "wrong", round(float((F["gap"][~y] < 1e-6).mean()), 3)); R, U = {}, {}
    for name, cols in dict(image=["image"], look=["look"], share=["share"], image_share=["image", "share"], look_share=["look", "share"], image_look_share=["image", "gap", "share"]).items():
        X = np.stack([F[c] for c in cols], 1); a, l, u = [], [], np.zeros(len(ids))
        for s in range(SPLITS):
            fold, p = np.random.default_rng(415 + s).integers(0, 5, len(ids))[img], np.zeros(len(y))
            for g in range(5):
                m = fold != g; p[~m] = G.predict(G.fit(X[m], y[m], np.zeros(m.sum(), int), [0]), X[~m])
            a.append(G.second.auc(p, y, np.ones(len(y)))); l.append(-np.mean(np.log(np.where(y, p, 1 - p) + 1e-12)))
            for i, j in N.C.worst(T, p).items():
                u[img[j]] += (1 if not y[j] else -1) / SPLITS
        R[name] = dict(auroc=float(np.mean(a)), log_loss=float(np.mean(l)), flags_U=float(100 * u.sum() / 3000)); U[name] = u; print(f"{name:17s}", {k: round(v, 4) for k, v in R[name].items()})
    w = np.random.default_rng(415).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 4000)
    for a in ("look_share", "image_look_share"):
        d = U[a] - U["image_share"]; R[f"{a} - image_share"] = [float(100 * d.sum() / 3000), *(100 * np.quantile(w @ d, [.025, .975]) / 3000).round(3).tolist()]; print(a, "- image_share, flags U", R[f"{a} - image_share"])
    cache.save_json(R, HERE / "look_in_check.json")


if __name__ == "__main__":
    main()
