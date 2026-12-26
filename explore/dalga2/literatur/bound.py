"""How much can a doubter of whole captions buy? (agent "literatur"). CPU, seconds.

    .venv/bin/python explore/dalga2/literatur/bound.py [folder with M-HalDetect train_raw.json val_raw.json]

1. Arithmetic, not a measurement: a doubter with a given AUROC (equal-variance normal scores, an assumption), base rate of faulty captions PI (all_random.json, after LCR),
   effect of one "say" rewrite on faulty and on clean captions (../sorulmayan/need.json). The largest doubted share with precision >= the 2:1 bar, and the fall in faulty captions.
2. Size and kinds of the human-marked faults of M-HalDetect (Gunjal et al., AAAI 2024), and its images that are also in cocofit / cocodev. The test manifests are not opened: that overlap is only estimated.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
PI = .19
FAULTY, CLEAN = dict(better=.78, worse=.04, clean=.66), dict(better=.21, worse=.35, clean=.84)      # shares after a rewrite, sorulmayan/BEKLENTI.md
KINDS = dict(number=r"\b(two|three|four|five|six|seven|eight|nine|ten|several|a couple of|a pair of|\d+)\b", colour=r"\b(red|blue|green|yellow|white|black|brown|orange|pink|purple|gray|grey)\b", position=r"\b(left|right|behind|in front of|next to|background|foreground|on top of|near|beside)\b", action=r"\b(sitting|standing|holding|walking|riding|playing|eating|looking|wearing|talking|running|lying|carrying|watching)\b")


def cdf(x):
    from math import erf
    return .5 * (1 + np.vectorize(erf)(np.asarray(x) / 2 ** .5))


def quantile(p):
    lo, hi = -8., 8.
    for _ in range(80):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if cdf(mid) < p else (lo, mid)
    return lo


def buys(auroc):
    d = 2 ** .5 * quantile(auroc); x = np.linspace(-6, 8, 28001); tpr, fpr = 1 - cdf(x - d), 1 - cdf(x); share = PI * tpr + (1 - PI) * fpr; p = PI * tpr / np.maximum(share, 1e-12)
    need = p * (FAULTY["better"] - 2 * FAULTY["worse"]) + (1 - p) * (CLEAN["better"] - 2 * CLEAN["worse"]) >= 0; k = np.where(need & (share > 1e-6))[0]
    if not len(k): return dict(auroc=auroc, share=0., precision=None, faulty_after=PI)
    k = k[np.argmax(share[k])]; gain = share[k] * (p[k] * FAULTY["clean"] - (1 - p[k]) * (1 - CLEAN["clean"])); return dict(auroc=auroc, share=round(float(share[k]), 3), caught=round(float(tpr[k]), 3), precision=round(float(p[k]), 3), faulty_after=round(float(PI - gain), 3))


out = dict(bound=[buys(a) for a in (.70, .74, .80, .85, .90, .95)])
if __name__ == "__main__" and len(sys.argv) > 1:
    rows = {s: json.loads((Path(sys.argv[1]) / f"{s}_raw.json").read_text()) for s in ("train", "val")}; allr = rows["train"] + rows["val"]; images = {r["image"] for r in allr}; seg = [(a["label"], a["text"]) for r in allr for a in r["annotations"]]; bad = [t.lower() for l, t in seg if l == "INACCURATE"]
    ours = {part: {i["file"] for i in json.loads((ROOT / f"data/coco/karpathy_{part}.json").read_text())["images"]} for part in ("fit", "dev") if (ROOT / f"data/coco/karpathy_{part}.json").exists()}
    out["mhaldetect"] = dict(descriptions=len(allr), images=len(images), segments={l: sum(a == l for a, _ in seg) for l in sorted({l for l, _ in seg})}, median_words=dict(all=float(np.median([len(t.split()) for _, t in seg])), inaccurate=float(np.median([len(t.split()) for t in bad]))), inaccurate_naming={k: round(float(np.mean([bool(re.search(p, t)) for t in bad])), 3) for k, p in KINDS.items()}, shared_images={k: len(images & v) for k, v in ours.items()}, expected_shared_with_test=round(len(images) * 5000 / 40504))
if __name__ == "__main__": print(json.dumps(out, indent=1)); (HERE / "bound.json").write_text(json.dumps(out, indent=1))
