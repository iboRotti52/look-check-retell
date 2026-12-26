"""Can the detector judge the COCO words our November list leaves out? (protocol, "Kapsam"). Small Mac job.

    python explore/combined/offlist.py score | report       # -> out/offlist_scores.npz, offlist.json
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import named as N  # noqa: E402
import final_gate as G  # noqa: E402
from human_gate import coco_object  # noqa: E402
from lcr import cache, chair, coco, config, data  # noqa: E402

OUT, N_ABSENT = HERE / "out" / "offlist_scores.npz", 500
SPLITS = ("cocofit0", "cocofit1", "cocofit2", "cocodev0", "cocodev1")


def claims_off(metric):
    out = []
    for s in SPLITS:
        for r in cache.load_json(config.CACHE / "pipeline" / f"A_{s}_lcr4.json"):
            h = coco.row(r["id"]); truth = metric.ground_truth(h["objects"], h["captions"]); have = {coco_object(r["draft"], c, metric) for c in r["claims"]}
            out += [dict(id=r["id"], obj=o, right=o in truth) for o in sorted(set(metric.mentions(r["draft"])) - have - {"person", "orange"})]
    return out


def score():
    from second_look import batches, best_logits
    from lcr import check
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); T = claims_off(metric); names = sorted({t["obj"] for t in T}); every = [r["id"] for s in SPLITS[:3] for r in cache.load_json(config.CACHE / "pipeline" / f"A_{s}_lcr4.json")]
    ids = sorted({t["id"] for t in T}); more = [every[i] for i in np.random.default_rng(417).permutation(len(every))[:N_ABSENT]]; ids += sorted(set(more) - set(ids)); N.fetch(ids); print(len(ids), "images", len(names), "names", flush=True)
    det = check.Detector(); q = det.text_embeddings([N.naming.WORD.get(n, n) for n in names]); res = []
    for chunk, ims in batches(ids, 8, data.load_image):
        res += [best_logits(p, q) for p in det.proposals(ims)]
        if len(res) % 200 < 8:
            print(len(res), "/", len(ids), flush=True)
    np.savez_compressed(OUT, ids=np.array(ids), names=np.array(names), res=np.array(res), background=np.array(sorted(more)))


def table(metric):
    z = np.load(OUT); at = {i: k for k, i in enumerate(z["ids"])}; col = {n: j for j, n in enumerate(z["names"])}; T = claims_off(metric); R = z["res"]; back = [at[i] for i in z["background"]]
    said = {}
    for t in T:
        said.setdefault(t["obj"], set()).add(at[t["id"]])
    centre = {n: float(R[[k for k in back if k not in said.get(n, ())], j].mean()) for n, j in col.items()}
    return [dict(t, margin=float(R[at[t["id"]], col[t["obj"]]]) - centre[t["obj"]], raw=float(R[at[t["id"]], col[t["obj"]]])) for t in T]


def report():
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); T = table(metric); y = np.array([t["right"] for t in T]); one = np.ones(len(y)); auc = lambda k, m: float(G.second.auc(np.array([t[k] for t in T])[m], y[m], one[m]))
    fit = np.array([t["id"].startswith("cocofit") for t in T]); R = {k: dict(all=auc(k, one > 0), fit=auc(k, fit), dev=auc(k, ~fit)) for k in ("margin", "raw")}; R["counts"] = dict(claims=len(T), wrong=int((~y).sum()), fit_wrong=int((~y & fit).sum()))
    R["go"] = R["margin"]["all"] >= .85; print(R); by = {}
    for t in T:
        by.setdefault(t["obj"], []).append(t)
    for o, v in sorted(by.items(), key=lambda q: -sum(not t["right"] for t in q[1]))[:14]:
        w = [t["margin"] for t in v if not t["right"]]; r = [t["margin"] for t in v if t["right"]]; print(f"{o:14s} n {len(v):3d} wrong {len(w):2d} median margin wrong {np.median(w) if w else float('nan'):+.1f} right {np.median(r) if r else float('nan'):+.1f}")
    cache.save_json(R, HERE / "offlist.json")


if __name__ == "__main__":
    coco.register(); dict(score=score, report=report)[sys.argv[1]]()
