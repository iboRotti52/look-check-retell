"""COCO side: splits, human object labels, gate features. Label definitions as in explore/evidence and explore/decoding."""
import numpy as np

from zoom import OUT, P, cache, trust
from lcr import chair, coco

FIT, DEV = ["cocofit0", "cocofit1", "cocofit2"], ["cocodev0", "cocodev1"]
BASE = ("margin", "share", "lp", "vis_gain", "entropy")


def register():
    coco.SHARDS["fit"]                                              # needs explore/evidence/cocofit_split.patch, now in lcr/coco.py
    coco.register()


def coco_metric():
    return chair.Chair.load(coco.ROOT / "chair_synonyms.txt")


def claim_class(metric, word):
    """The COCO object a drafted word counts as in CHAIR; None: COCO cannot judge it, so this route leaves it alone."""
    m = metric.mentions(word.replace("tshirt", "t-shirt"))
    return m[0] if m else None


def truth(metric, iid):
    m = coco.row(iid)
    return metric.ground_truth(m["objects"], m["captions"])


def load(split):
    rec = f"A_{split}_lcr4"
    share = {i: v["sample"] for i, v in cache.load_json(P / f"{rec}_cons.json").items()}
    return cache.load_json(P / f"{rec}.json"), cache.load_json(P / f"{rec}_capsig.json"), share, cache.load_json(OUT / f"zoom_{split}.json")


def features(claim, sig, share, probe):
    """{name: value} for a probed claim, None otherwise."""
    f = trust.features(claim, sig)
    if f is None or probe is None:
        return None
    return dict(probe, margin=f[0], share=share.get(claim["cls"], 0.), lp=f[1], vis_gain=f[2], entropy=f[3])


def flagged(row, sig, share, probe, model):
    out = []
    for c in row["claims"]:
        f = features(c, sig, share, probe.get(c["cls"]))
        if f is not None:
            x = [f.get(k, np.nan) for k in model["features"]]
            if np.isfinite(x).all() and trust.p_supported(model, x) < .5:
                out.append(c)
    return out
