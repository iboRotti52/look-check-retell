"""Complete the COCO truth of our splits with LVIS v1 and Visual Genome objects -> data/coco/extra_<part>.json. CPU.

    python scripts/61_complete_labels.py --split fit dev          # test: only after the freeze
"""
import argparse

import _common  # noqa: F401
import runpy
from pathlib import Path

from lcr import cache, chair, coco, config, labels

S = runpy.run_path(str(Path(__file__).with_name("55_coco_chair.py")))
VG = "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/objects_v1_2.json.zip"
LVIS = "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", nargs="+", default=["fit", "dev"], choices=list(coco.SHARDS)); a = ap.parse_args()
    if "test" in a.split:
        config.require_frozen("test")
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); rows = {p: coco.manifest(p) for p in a.split}
    want = {r["image_id"] for p in rows for r in rows[p]}; extra = {i: dict(pos=set(), neg=set(), vg=False, lvis=False) for i in want}
    for path in (S["source"]("lvis_v1_val.json.zip"), S["download"](LVIS, coco.ROOT / "lvis_v1_train.json.zip")):
        for i, v in labels.from_lvis(metric, labels.lvis_json(path), want).items():
            extra[i]["pos"] |= v["pos"]; extra[i]["neg"] |= v["neg"]; extra[i]["lvis"] = True
    coco_of = {x["image_id"]: x["coco_id"] for x in S["zipped_json"](S["source"]("vg_image_data.json.zip")) if x["coco_id"]}
    for i, v in labels.from_vg(metric, S["zipped_json"](S["download"](VG, coco.ROOT / "vg_objects_v1_2.json.zip")), coco_of, want).items():
        extra[i]["pos"] |= v; extra[i]["vg"] = True
    for p in rows:
        ids = [r["image_id"] for r in rows[p]]
        cache.save_json({i: dict(extra[i], pos=sorted(extra[i]["pos"]), neg=sorted(extra[i]["neg"] - extra[i]["pos"])) for i in ids}, coco.ROOT / f"extra_{p}.json")
        print(p, len(ids), "images; LVIS", sum(extra[i]["lvis"] for i in ids), "VG", sum(extra[i]["vg"] for i in ids), "either", sum(extra[i]["lvis"] or extra[i]["vg"] for i in ids))
