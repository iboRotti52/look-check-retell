"""The third eye: "is this thing in the image?" for things outside the 80 COCO objects, from the verified answers of LVIS (protocol, "Üçüncü göz").

    python explore/learned/thingeye.py pack                            # Mac: lvis_v1_train.json.zip -> data/coco/lvis_answers.json.gz (image -> present, verified absent)
    python explore/learned/thingeye.py train                           # GPU, resumes -> data/cache/learned/thing/tagger.pt
    python explore/learned/thingeye.py apply --split cocofit0 ...       # -> data/cache/learned/thing/tag_<split>.npz
Only answers that a person gave are used: a thing is present if LVIS has a mask of it, absent if an annotator checked the image for it. Everything else teaches nothing. Images: those of LVIS train that are in COCO train2014.
Encoder and pooling start from the eye for the 80 objects (tagger.pt); the questions are new.
"""
import argparse
import collections
import gzip
import json
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import tagger as T  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

STORE, SMALL, FEWEST, FIRST = config.CACHE / "learned/thing", coco.ROOT / "lvis_answers.json.gz", 80, config.CACHE / "learned/tagger.pt"


def pack():
    import re
    import zipfile
    z = zipfile.ZipFile(coco.ROOT / "lvis_v1_train.json.zip"); D = json.load(z.open(z.namelist()[0])); pos = collections.defaultdict(set)
    for a in D["annotations"]:
        pos[a["image_id"]].add(a["category_id"])
    plain = lambda s: re.sub(r"\(.*?\)", "", s).replace("_", " ").replace("-", " ").strip().lower()
    out = dict(names={str(c["id"]): [c["name"], sorted({plain(s) for s in c["synonyms"]})] for c in D["categories"]}, images={str(i["id"]): [sorted(pos[i["id"]]), sorted(i["neg_category_ids"])] for i in D["images"]})
    with gzip.open(SMALL, "wt") as f:
        json.dump(out, f, separators=(",", ":"))
    print(len(out["images"]), "images", SMALL.stat().st_size // 1024, "KiB")


def answers():
    with gzip.open(SMALL, "rt") as f:
        return json.load(f)


def labels(metric):
    """(training rows, labels, held-out rows, labels): 1 present, 0 checked and absent, -1 nobody looked."""
    from claim_features import train_manifest
    A = answers(); of = lambda r: A["images"].get(r["id"].split("_")[1]); rows = [r for r in train_manifest(T.IMAGES) if of(r)]; n = collections.Counter(c for r in rows for c in of(r)[0]); m = collections.Counter(c for r in rows for c in of(r)[1])
    ids = [int(c) for c, (_, s) in A["names"].items() if n[int(c)] >= FEWEST and m[int(c)] >= FEWEST and not any(metric.mentions(x) for x in s)]; at = {c: k for k, c in enumerate(ids)}; Y = np.full((len(rows), len(ids)), -1, np.float32)
    for y, r in zip(Y, rows):
        for v, q in zip((1, 0), of(r)):
            y[[at[c] for c in q if c in at]] = v
    STORE.mkdir(parents=True, exist_ok=True); cache.save_json([A["names"][str(c)][0] for c in ids], STORE / "names.json"); keep = (Y >= 0).any(1); rows, Y = [r for r, k in zip(rows, keep) if k], Y[keep]; print(len(rows), "images,", len(ids), "things, answers per image", round(float((Y >= 0).sum(1).mean()), 1), "present", round(float((Y == 1).sum() / (Y >= 0).sum()), 3), flush=True)
    o = np.random.default_rng(2026).permutation(len(rows)); held, fit = np.sort(o[:3000]), np.sort(o[3000:]); return [rows[i] for i in fit], Y[fit], [rows[i] for i in held], Y[held]


def loss(s, y):
    import torch
    w = y >= 0; return (torch.nn.functional.binary_cross_entropy_with_logits(s, y.clamp(min=0), reduction="none") * w).sum() / w.sum().clamp(min=1)


def install():
    import torch
    from transformers import SiglipVisionModel
    F = torch.nn.functional; T.F = types.SimpleNamespace(binary_cross_entropy_with_logits=loss, scaled_dot_product_attention=F.scaled_dot_product_attention); T.OUT, T.HERE, T.rows_and_labels, T.names = STORE, STORE, labels, lambda metric: cache.load_json(STORE / "names.json")

    def build():
        torch.manual_seed(415); m = T.Tagger(SiglipVisionModel.from_pretrained(T.BACKBONE, revision=T.REVISION), len(cache.load_json(STORE / "names.json"))); z = torch.load(FIRST, map_location="cpu", weights_only=True)["model"]; m.load_state_dict({n: p.float() for n, p in z.items() if n not in ("query", "weight", "bias")}, strict=False); torch.nn.init.constant_(m.bias, -1.); return m
    T.build = build


def report(bs, workers):
    """AUROC per thing among held-out images that somebody checked."""
    import torch
    from claim_features import train_image
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); _, _, held, Y = labels(metric); dev = config.device(); model, names = T.load(dev); s = T.predict(model, torch.utils.data.DataLoader(T.Images(held, train_image, model.vision.config.image_size), bs, num_workers=workers), dev); R = {}
    for k, n in enumerate(names):
        p, q = s[Y[:, k] == 1, k], s[Y[:, k] == 0, k]
        if len(p) >= 8 and len(q) >= 8:
            R[n] = dict(auroc=round(float((p[:, None] > q[None]).mean()), 3), present=len(p), absent=len(q))
    v = [r["auroc"] for r in R.values()]; print(len(R), "things, mean AUROC", round(float(np.mean(v)), 3), "worst", sorted((r["auroc"], n) for n, r in R.items())[:12]); cache.save_json(dict(mean=float(np.mean(v)), things=R), STORE / "report.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["pack", "train", "apply", "report"]); ap.add_argument("--split", nargs="+"); ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--bs", type=int, default=24); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--lr", type=float, default=2e-4); a = ap.parse_args(); coco.register()
    if a.cmd == "pack":
        pack()
    elif a.cmd == "train":
        labels(chair.Chair.load(coco.ROOT / "chair_synonyms.txt")); install(); T.train(a.epochs, a.bs, a.workers, a.lr)
    else:
        install(); report(2 * a.bs, a.workers) if a.cmd == "report" else T.apply(a.split, 2 * a.bs, a.workers)
