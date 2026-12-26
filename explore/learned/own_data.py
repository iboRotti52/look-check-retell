"""The row "Flickr8k only" (protocol, "Check yalnız Flickr8k ile" and "Kişi sorusu geçti"): the same Look, Check and Retell with eyes taught by nothing but Flickr8k's training pictures and their captions. No COCO picture or label is used; the word eye and the action step, which learned from COCO captions, are left out, so Retell takes the first believed repair in order (Look's place, cut, own captions).

    things   "is it there?" for COCO's 80 object names, learned from 5,500 pictures: named by one of five people or not (flickr_eye.py)
    people   man, woman, boy, girl: "is this the word that people use here?", learned from 5,500 pictures (explore/flickr/check/fliceye.py, version v2); asked only where no thing is doubted

    python explore/learned/own_data.py --split test        # GPU, after the records and the GIT drafts of that split -> data/cache/learned/own/, explore/combined/out/own_{things,people}/sys_<stem>.json; resumes
rows(stem): {image: caption}, CPU. own_data_belief.json: scale and offset of each eye, fitted on 500 further Flickr8k training pictures.
"""
import argparse
import math
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE)]
import eye_system as Y  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402
from once import once  # noqa: E402

EYE, OUT, PARTS = config.CACHE / "learned/own", ROOT / "explore/combined/out", ("things", "people")


def answers(part, split, W, metric, B):
    """One pass of eye_system.py with the answers in own/<part>/learned/tag_<split>.npz, for our drafts and those of GIT."""
    keep = Y.OUT, Y.config; Y.OUT, Y.config = OUT / f"own_{part}", types.SimpleNamespace(CACHE=EYE / part); Y.OUT.mkdir(parents=True, exist_ok=True)
    try:
        for s in (split, f"{split}-git"):
            Y.run(s, W, metric, B, False)
    finally:
        Y.OUT, Y.config = keep


def look(T, name, split):
    """tag_<split>.npz of the eye <name>.pt"""
    d = EYE / name; (d / "learned").mkdir(parents=True, exist_ok=True); dst = d / f"learned/tag_{split}.npz"
    if not dst.exists():
        (d / "tagger.pt").unlink(missing_ok=True); (d / "tagger.pt").symlink_to((EYE / f"{name}.pt").resolve()); T.OUT = d; T.apply([split], 48, 8); (d / f"tag_{split}.npz").rename(dst)
    return dst


def run(split):
    import tagger as T
    config.require_frozen(split); b = cache.load_json(HERE / "own_data_belief.json"); W = Y.Writer(); look(T, "things", split); answers("things", split, W, chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), lambda v: 1 / (1 + math.exp(-(b["things"][0] * v + b["things"][1]))))
    import offlist_extract                                                      # its folder is on the path only after eye_system.Writer
    sys.path.insert(0, str(ROOT / "explore/flickr/check")); import fliceye as F
    F.home = lambda arm: EYE / "people"; F.install("v2"); raw = EYE / "people/raw"; dst = EYE / f"people/learned/tag_{split}.npz"
    if not dst.exists():
        look(T, "people", split); raw.mkdir(exist_ok=True); dst.rename(raw / f"{split}.npz"); z = np.load(raw / f"{split}.npz"); n = list(map(str, z["names"])); L = [dict(zip(n, map(float, v))) for v in z["logits"]]
        np.savez_compressed(dst, ids=z["ids"], names=np.array(F.N.NAMES), logits=np.array([[F.judged(row, *b["people"])[k] for k in F.N.NAMES] for row in L], np.float32))      # beliefs, no longer logits
    offlist_extract.positions = F.positions; answers("people", split, W, F.Things(), float)


def rows(stem):
    """A doubted thing goes first; a person word is repaired only where no thing was doubted."""
    keep = Y.OUT; R = {}
    try:
        for part in PARTS:
            Y.OUT = OUT / f"own_{part}"; R[part] = Y.captions(stem)["system"], set(cache.load_json(Y.OUT / f"sys_{stem}.json")["doubted"])
    finally:
        Y.OUT = keep
    (a, things), (b, people) = R["things"], R["people"]; return {i: once(b[i] if i in people - things else t) for i, t in a.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True); a = ap.parse_args(); coco.register(); run(a.split)
