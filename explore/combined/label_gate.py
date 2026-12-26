"""Is the gate limited by missing COCO labels? (protocol, "Tasarımın yeniden açılması: etiket gürültüsü"). CPU -> label_gate.json

T+ = COCO truth completed with LVIS and Visual Genome (scripts/61). Both gates are scored on T+, out of fold, mean of 20 splits.
"""
import collections
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import final_gate as G  # noqa: E402
import human_gate as hg  # noqa: E402
from lcr import cache, chair, coco, labels  # noqa: E402

SPLITS = 20


def main():
    G.SOURCES = ("",); T = G.load(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); extra = cache.load_json(coco.ROOT / "extra_fit.json")
    claims = {(r["id"], c["cls"]): (r["draft"], c) for k in range(3) for r in cache.load_json(G.P / f"A_cocofit{k}_lcr4.json") for c in r["claims"]}
    for t in T:
        t["obj"] = hg.coco_object(*claims[t["id"], t["cls"]], metric); t["extra"] = extra[str(coco.row(t["id"])["image_id"])]
        t["right+"] = t["right"] or t["obj"] in t["extra"]["pos"]
    y, z = (np.array([t[k] for t in T], bool) for k in ("right", "right+")); X = np.array([[t[f] for f in G.BASE] for t in T], float)
    state = np.array(["" if t["right"] else labels.state(t["obj"], t["extra"]) for t in T])
    ids, img = np.unique([t["id"] for t in T], return_inverse=True); src = np.zeros(len(y), int)

    def oof(target, seed):
        fold, p = np.random.default_rng(415 + seed).integers(0, 5, len(ids))[img], np.zeros(len(y))
        for g in range(5):
            p[fold == g] = G.predict(G.fit(X[fold != g], target[fold != g], src[fold != g], [0]), X[fold == g])
        return p
    P = {n: np.stack([oof(t, s) for s in range(SPLITS)]) for n, t in (("old", y), ("new", z))}
    W = np.random.default_rng(415).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 1000)

    def per_image(p, truth):                                           # mean over splits of right minus wrong removals, per image
        return np.bincount(img, np.where(p < .5, np.where(truth, -1., 1.), 0.).mean(0), len(ids))

    def ci(v):
        return dict(U=float(100 * v.sum() / 3000), ci95=np.quantile(100 * (W @ v) / 3000, [.025, .975]).round(3).tolist())
    R = dict(claims=len(T), wrong_coco=int((~y).sum()), wrong_plus=int((~z).sum()), states=dict(collections.Counter(state[~y])),
             missing_by_object=dict(collections.Counter(t["obj"] for t, s in zip(T, state) if s == labels.STATES[0]).most_common()),
             flagged_wrong_by_state={s: float(((P["old"] < .5) & (state == s)).sum(1).mean()) for s in labels.STATES},
             old_gate_old_truth=ci(per_image(P["old"], y)), old_gate=ci(per_image(P["old"], z)), new_gate=ci(per_image(P["new"], z)),
             difference=ci(per_image(P["new"], z) - per_image(P["old"], z)),
             flags={n: dict(wrong=float(((p < .5) & ~z).sum(1).mean()), right=float(((p < .5) & z).sum(1).mean())) for n, p in P.items()})
    R["adopted"] = R["difference"]["ci95"][0] > 0
    m = G.fit(X, z, src, [0]); R["gate"] = dict(m, features=G.BASE, name="belief", data="beam", fitted_on="cocofit, COCO + LVIS + Visual Genome labels; no VQA witness")
    cache.save_json(R, HERE / "label_gate.json")
    for k, v in R.items():
        print(k, v)
    for s in labels.STATES:
        print("\n" + s); [print(f"  {t['obj']:14s} {claims[t['id'], t['cls']][0]}") for t, q in zip(T, state) if q == s]


if __name__ == "__main__":
    main()
