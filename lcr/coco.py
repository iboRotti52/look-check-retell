"""COCO images as extra splits of `lcr.data` (scripts/55_coco_chair.py). No captioner or detector is trained on them.

Three disjoint sets, each put in one fixed random order (config.SEED) and cut into splits of 1,000 images:
- test: all 5,000 images of the Karpathy *test* split, `coco0` ... `coco4`. Read once, with the frozen method.
- dev: the first 2,000 of the 5,000 Karpathy *val* images in that order, `cocodev0` and `cocodev1`. Method selection.
- fit: the other 3,000 of those Karpathy val images, `cocofit0` ... `cocofit2`. Gates are fitted here (explore/evidence).
Ids look like `coco3_0042` or `cocodev1_0007`, which `data.parse_id` already reads, so every cache lands in its own
file (`blip/coco3.f16.npy`, `owl/coco3.npz`) next to the Flickr8k ones. `register()` teaches `data.num_images`,
`data.load_image` and `data.references` these names at run time; any other split still goes to the original functions.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image

from . import cache, config, data

ROOT = config.DATA / "coco"
IMAGES = ROOT / "val2014"
SHARD = 1000
PREFIX = dict(test="coco", dev="cocodev", fit="cocofit")
SHARDS = dict(test=5, dev=2, fit=3)
START = dict(test=0, dev=0, fit=2000)       # first image of the part in the fixed order of its Karpathy split


def manifest_path(part: str):
    return ROOT / f"karpathy_{part}.json"


def split_name(shard: int, part: str = "test") -> str:
    return f"{PREFIX[part]}{shard}"


def locate(split: str) -> tuple[str, int] | None:
    """(part, shard) of a COCO split name, None for any other split."""
    return next(((p, k) for p in SHARDS for k in range(SHARDS[p]) if split == split_name(k, p)), None)


def is_coco(split: str) -> bool:
    return locate(split) is not None


def fixed_order(coco_ids) -> list[int]:
    """The one order all splits are cut from; independent of the order of the input."""
    ids = sorted(coco_ids)
    return [ids[i] for i in np.random.default_rng(config.SEED).permutation(len(ids))]


@lru_cache(maxsize=None)
def manifest(part: str = "test") -> list[dict]:
    path = manifest_path(part)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run scripts/55_coco_chair.py prepare --split {part} first")
    return cache.load_json(path)["images"]


def row(iid: str) -> dict:
    split, idx = data.parse_id(iid)
    where = locate(split)
    if where is None or not 0 <= idx < SHARD:
        raise KeyError(iid)
    return manifest(where[0])[where[1] * SHARD + idx]


def _num_images(split):
    part, k = locate(split)
    return len(manifest(part)[k * SHARD:(k + 1) * SHARD])


def _load_image(iid):
    with Image.open(IMAGES / row(iid)["file"]) as im:
        return im.convert("RGB")


def _references(iid):
    return [c.strip() for c in row(iid)["captions"]]


def _route(original, ours, split_of):
    def f(key):
        return ours(key) if is_coco(split_of(key)) else original(key)
    f.coco = True
    return f


def register():
    """Idempotent."""
    if getattr(data.num_images, "coco", False):
        return
    data.num_images = _route(data.num_images, _num_images, lambda split: split)
    data.load_image = _route(data.load_image, _load_image, lambda iid: data.parse_id(iid)[0])
    data.references = _route(data.references, _references, lambda iid: data.parse_id(iid)[0])
