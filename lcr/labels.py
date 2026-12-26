"""COCO object labels completed with two other human sources on the same images: LVIS v1 and Visual Genome (protocol, "etiket gürültüsü").

`build` maps their names to COCO classes with CHAIR's own synonym rules. Additions can only turn "wrong" into "right".
LVIS also lists, per image, categories that annotators verified to be absent; those confirm a wrong word.
"""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

SEG = re.compile(rb'"segmentation":\s*(\[\[.*?\]\]|\[\]|\{.*?\}),?')
STATES = ("missing label", "verified wrong", "unresolved")


def lvis_json(path: Path) -> dict:
    """An LVIS file without its polygons, which are most of it and are not used."""
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    return json.loads(re.sub(rb",\s*}", b"}", SEG.sub(b"", raw)))


def classes(metric, name: str) -> set[str]:
    return set(metric.mentions(name.replace("_", " ").split("(")[0]))


def from_lvis(metric, d: dict, wanted: set[int]) -> dict[int, dict]:
    """image id -> {"pos", "neg"}: COCO classes with a box / verified absent. A class is absent only if every LVIS
    category that maps to it is; one absent kind of table says nothing about tables."""
    to = {c["id"]: classes(metric, c["name"]) for c in d["categories"]}
    members = {}
    for i, cs in to.items():
        for c in cs:
            members.setdefault(c, set()).add(i)
    out = {}
    for im in d["images"]:
        if im["id"] in wanted:
            gone = set(im["neg_category_ids"])
            out[im["id"]] = dict(pos=set(), neg={c for c, m in members.items() if m <= gone})
    for a in d["annotations"]:
        if a["image_id"] in out:
            out[a["image_id"]]["pos"] |= to[a["category_id"]]
    return out


def from_vg(metric, objects: list, coco_of: dict[int, int], wanted: set[int]) -> dict[int, set]:
    out = {}
    for im in objects:
        i = coco_of.get(im["image_id"])
        if i in wanted:
            out.setdefault(i, set()).update(c for o in im["objects"] for n in o["names"] for c in classes(metric, n))
    return out


def state(cls: str, extra: dict) -> str:
    """What the other sources say about a word COCO calls wrong."""
    if cls in extra["pos"]:
        return STATES[0]
    return STATES[1] if cls in extra["neg"] else STATES[2]
