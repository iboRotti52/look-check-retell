"""The witness's doubt against people's object labels (COCO boxes and captions, CHAIR), development pictures.   CPU"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "explore/dalga2/ana", "")]
import witness as W  # noqa: E402
import witness_system as WS  # noqa: E402
from lcr import cache, chair, coco  # noqa: E402

coco.register(); M, Q, D, R = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), WS.merged("doubt"), WS.load(WS.OUT / "items.json"), {}
for name, x in (("drafts", ""), ("LCR", "+lcr")):
    C = {i: t for s in ("cocodev0", "cocodev1") for i, t in D[s + x].items()}; y, w = [], []
    for i, t in C.items():
        r = coco.row(i); y.append(bool(set(M.mentions(t)) - {"orange"} - M.ground_truth(r["objects"], r["captions"]))); w.append(Q[f"{i}|{t}"]["wrong"])
    d = [v > 0 for v in w]; R[name] = dict(captions=len(y), wrong_object=sum(y), doubted=sum(d), caught=sum(a and b for a, b in zip(y, d)), auroc=round(W.auroc(w, y), 3)); print(name, R[name])
cache.save_json(R, HERE / "witness_objects.json")
