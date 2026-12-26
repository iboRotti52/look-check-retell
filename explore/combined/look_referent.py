"""When the word is wrong, does Look point at the thing that was misnamed? COCO's human boxes (protocol, "Look'un gerçek işi"). CPU -> look_referent.json"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "zoom"), str(HERE.parent / "evidence"), str(HERE.parents[1]), str(HERE.parents[1] / "scripts")]
from human_gate import coco_object  # noqa: E402
from zoom import boxes  # noqa: E402
import ladder as L  # noqa: E402
from lcr import cache, chair, coco  # noqa: E402


def iou(a, B):
    x0, y0, x1, y1 = np.maximum(a[0], B[:, 0]), np.maximum(a[1], B[:, 1]), np.minimum(a[2], B[:, 2]), np.minimum(a[3], B[:, 3]); i = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - i + 1e-9)


def inside(a, B):
    c = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2; return (B[:, 0] <= c[0]) & (c[0] <= B[:, 2]) & (B[:, 1] <= c[1]) & (c[1] <= B[:, 3])


def human_boxes(metric):
    """image id -> [(CHAIR class, supercategory, box in 0-1)], and CHAIR class -> supercategory."""
    d = json.loads(re.sub(rb'"segmentation":\s*(\[\[.*?\]\]|\{.*?\}),', b"", (coco.ROOT / "instances_val2014.json").read_bytes()))
    cat = {c["id"]: (metric.node[c["name"]], c["supercategory"]) for c in d["categories"]}; size = {i["id"]: (i["width"], i["height"]) for i in d["images"]}; out = collections.defaultdict(list)
    for a in d["annotations"]:
        W, H = size[a["image_id"]]; x, y, w, h = a["bbox"]; out[a["image_id"]].append((*cat[a["category_id"]], [x / W, y / H, (x + w) / W, (y + h) / H]))
    return out, dict(cat.values()), size


def main():
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); H, sup, size = human_boxes(metric); rows, skipped = [], collections.Counter()
    for split in ("fit", "dev"):
        T, _ = L.claims_and_p(split); R = {r["id"]: r for n in L.names(split) for r in cache.load_json(L.G.P / f"A_{n}_lcr4.json")}
        for t in T:
            r = R[t["id"]]; c = next(x for x in r["claims"] if x["cls"] == t["cls"]); o = coco_object(r["draft"], c, metric); iid = coco.row(t["id"])["image_id"]
            ref = np.array([b for k, s, b in H[iid] if (k == o if t["right"] else k != o and s == sup.get(o))]); reg = c["rec_att"].get("regions") or []
            if not len(ref) or not reg:
                skipped[split, "right" if t["right"] else "wrong"] += 1; continue
            B = boxes(r, c, size[iid], 1.2)[0]; top = [g["box"] for g in reg]
            f = lambda b: (float(iou(np.asarray(b, float), ref).max() >= .5), float(inside(b, ref).any())) if b is not None else (0., 0.)
            rows.append(dict(id=t["id"], cls=o, right=bool(t["right"]), names=sorted({k for k, s, b in H[iid] if k != o and s == sup.get(o)}), look=f(B["look"]), look3=(max(f(b)[0] for b in top), max(f(b)[1] for b in top)),
                             det=f(B.get("det")), ctrl=f(B.get("ctrl")), area=float((B["look"][2] - B["look"][0]) * (B["look"][3] - B["look"][1])), ref_area=float(max((b[2] - b[0]) * (b[3] - b[1]) for b in ref)), same=bool("det" in B and iou(B["look"], B["det"][None])[0] > .9)))
    out = dict(skipped={f"{a} {b}": n for (a, b), n in skipped.items()})
    for tag, S in (("wrong", [x for x in rows if not x["right"]]), ("right", [x for x in rows if x["right"]])):
        ids, g = np.unique([x["id"] for x in S], return_inverse=True); w = np.random.default_rng(415).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 4000)[:, g]; out[tag] = dict(claims=len(S), look_box_equals_detector_box=float(np.mean([x["same"] for x in S])))
        for m, name in ((0, "IoU>=.5"), (1, "centre inside")):
            v = {k: np.array([x[k][m] for x in S]) for k in ("look", "look3", "det", "ctrl")}
            out[tag][name] = {k: round(100 * float(a.mean()), 1) for k, a in v.items()} | {f"look - {k}": [round(100 * float((v["look"] - v[k]).mean()), 1), *np.round(100 * np.quantile((w @ (v["look"] - v[k])) / w.sum(1), [.025, .975]), 1).tolist()] for k in ("det", "ctrl")}
        print(tag, json.dumps(out[tag], indent=1))
    print(out["skipped"]); print(collections.Counter((x["cls"], tuple(x["names"])) for x in rows if not x["right"]).most_common(25)); cache.save_json(dict(out, rows=rows), HERE / "look_referent.json")


if __name__ == "__main__":
    main()
