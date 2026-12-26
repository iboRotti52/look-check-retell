"""Look's role: claims, labels, features and the claim gate. Definitions: explore/decoding/PLAN.md."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lcr import cache, chair, coco, config, data, subtract, trust  # noqa: E402

P = config.CACHE / "pipeline"
OUT = Path(__file__).resolve().parent / "out"
FIT, DEV = ["cocofit0", "cocofit1", "cocofit2"], ["cocodev0", "cocodev1"]
FILLS = ("mean", "blur")
BASE = ("margin", "share", "lp", "vis_gain", "entropy")
ARMS = {"base": (), "look": ("E_look", "E_look_ctrl"), "ctrl": ("E_ctrl1", "E_ctrl2"), "det": ("E_det", "E_det_ctrl"),
        "region": ("gap",), "region_other": ("gap_other",), "region_rand": ("gap_rand",)}


def register():
    """Adds the 3,000 Karpathy val images outside dev as cocofit0-2 (same order and file format as lcr.coco)."""
    if "fit" not in coco.PREFIX:
        coco.PREFIX["fit"], coco.SHARDS["fit"] = "cocofit", 3
    coco.register()


def features(claim, sig, share, probe, fill="mean"):
    """{name: value}, NaN where a probe has no answer; None for claims LCR-S may not touch."""
    if not subtract.eligible(claim, sig) or probe is None:
        return None
    m, lp, gain, ent = trust.features(claim, sig)
    e = {k: probe["lp"] - v for k, v in probe[fill].items()}
    nan = lambda v: np.nan if v is None else v
    return dict(margin=m, share=share.get(claim["cls"], 0.), lp=lp, vis_gain=gain, entropy=ent,
                E_look=e["look"], E_ctrl1=e["look_c1"], E_ctrl2=e["look_c2"], E_look_ctrl=(e["look_c1"] + e["look_c2"]) / 2,
                E_det=e["det"], E_det_ctrl=(e["det_c1"] + e["det_c2"]) / 2,
                gap=probe["X"] - nan(probe["R_look"]), gap_other=probe["X"] - nan(probe["R_other"]), gap_rand=probe["X"] - nan(probe["R_rand"]))


def coco_class(metric, word):
    m = metric.mentions(word.replace("tshirt", "t-shirt"))
    return m[0] if m else None


def load(split):
    rec = f"A_{split}_lcr4"
    share = {i: v["sample"] for i, v in cache.load_json(P / f"{rec}_cons.json").items()}
    return cache.load_json(P / f"{rec}.json"), cache.load_json(P / f"{rec}_capsig.json"), share, cache.load_json(OUT / f"look_probe_{split}.json")


def flagged(row, sig, share, models, gate, probe=None):
    """Same meaning as lcr.subtract.flagged. gate: a key of models['gates'] (S-look, S-lookbase); probe: this image's probes."""
    m, out = models["gates"][gate], []
    for c in row["claims"]:
        f = features(c, sig, share, (probe or {}).get(c["cls"]))
        if f is None:
            continue
        x = [f[k] for k in m["features"]]
        if np.isfinite(x).all() and trust.p_supported(m, x) < .5:
            out.append(c)
    return out
