"""Manifest of cocofit (CPU, local files), and script 55 stages on it (GPU).

    python explore/decoding/look_prepare.py manifest [file to write instead of data/coco/karpathy_fit.json]
    python explore/decoding/look_prepare.py stage features|records|signals|prepare [--shards ...]
"""
import runpy
import shutil
import sys
from pathlib import Path

from look_common import cache, coco, config, register


def script55():
    sys.path.insert(0, str(config.ROOT / "scripts"))
    return runpy.run_path(str(config.ROOT / "scripts/55_coco_chair.py"), run_name="coco55")


def manifest():
    path, ship, dev = coco.manifest_path("fit"), Path(__file__).with_name("karpathy_fit.json"), coco.manifest("dev")
    if not path.exists() and ship.exists():
        shutil.copy(ship, path)
    if not path.exists():
        m = script55()
        vg = {x["coco_id"] for x in m["zipped_json"](m["source"]("vg_image_data.json.zip")) if x["coco_id"]}
        lvis = {x["id"] for x in m["zipped_json"](m["source"]("lvis_v1_val.json.zip"))["images"]}
        rows = m["build_manifest"](cache.load_json(m["source"](m["KARPATHY"]["dev"])), m["instances"](), vg, lvis)
        assert [r["image_id"] for r in rows[:2000]] == [r["image_id"] for r in dev], "dev is not the head of the fixed order"
        cache.save_json(dict(order_seed=config.SEED, images=rows[2000:]), Path(sys.argv[2]) if len(sys.argv) > 2 else path)
        if len(sys.argv) > 2:
            return
    ids = {r["image_id"] for r in coco.manifest("fit")}
    test = {r["image_id"] for r in coco.manifest("test")} if coco.manifest_path("test").exists() else set()
    assert len(ids) == 3000 and not ids & {r["image_id"] for r in dev} and not ids & test
    print("cocofit: 3000 images, disjoint from dev" + (" and test" if test else ""))


if __name__ == "__main__":
    register()
    if sys.argv[1] == "manifest":
        manifest()
    else:
        stage = sys.argv[2]
        if not coco.manifest_path("fit").exists():
            raise SystemExit("karpathy_fit.json is missing: run `manifest` first")
        sys.argv = ["55_coco_chair.py", stage, "--split", "fit", *sys.argv[3:]]
        m = script55()
        m["main"]()
