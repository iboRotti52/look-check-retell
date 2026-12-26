"""How many caught wrong words could a better NAME repair at all? Wrong claims of beam drafts with a human box of another kind in the same supercategory. CPU -> error_kinds.json"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(HERE.parent / "evidence"), str(ROOT), str(ROOT / "scripts")]
import gatekeeper as K  # noqa: E402
import law  # noqa: E402
from human_gate import coco_object  # noqa: E402
from look_referent import human_boxes  # noqa: E402
from region_probe import iou  # noqa: E402
from lcr import cache, chair, coco  # noqa: E402

if __name__ == "__main__":
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); H, sup, _ = human_boxes(metric); R = {}
    for split in ("fit", "dev"):
        T, p, rows = law.fit_beam(metric, K.gate()) if split == "fit" else law.doubts("beam", metric, K.gate()); todo = law.C.worst(T, p); n = dict(caught=0, sibling_box=0, look_on_it=0); names = []
        for i, j in todo.items():
            t = T[j]
            if t["right"]:
                continue
            o = coco_object(rows[i]["draft"], dict(cls=t["cls"]), metric); kin = [(k, b) for k, s, b in H[coco.row(i)["image_id"]] if k != o and s == sup.get(o)]; reg = (next(c for c in rows[i]["claims"] if c["cls"] == t["cls"])["rec_att"].get("regions") or [{}])[0].get("box"); n["caught"] += 1; n["sibling_box"] += bool(kin)
            if kin and reg:
                v = iou(np.asarray([reg], np.float32), np.array([b for _, b in kin], np.float32))[0]; n["look_on_it"] += bool(v.max() >= .5); names.append((o, kin[int(v.argmax())][0], round(float(v.max()), 2)))
        R[split] = n; print(split, n, names)
    cache.save_json(R, HERE / "error_kinds.json")
