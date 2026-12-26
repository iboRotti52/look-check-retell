"""The gate's own margin (detector score over the whole image) for every object word in the draws. GPU or the Mac, detector only. -> data/cache/learned/veto.json

    python explore/learned/veto.py pairs.json      # [[image, class], ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[1])]
from lcr import cache, check, coco, config, data  # noqa: E402
from lcr.region_evidence import RegionChecker, proposal_logits  # noqa: E402

if __name__ == "__main__":
    coco.register(); by, out, det, chk = {}, {}, check.Detector(), RegionChecker.load()
    for i, c in json.load(open(sys.argv[1])):
        by.setdefault(i, []).append(c)
    ids = sorted(by)
    for b in range(0, len(ids), 8):
        for i, prop in zip(ids[b:b + 8], det.proposals([data.load_image(i) for i in ids[b:b + 8]])):
            lg = proposal_logits(prop, chk.queries); flat = np.full((24, 24), 1 / 576, np.float32); out[i] = {}
            for c in by[i]:
                r = chk.record(c, flat, prop, logits=lg); out[i][c] = None if r.get("tau_claim") is None or r.get("s_image_veto") is None else float(r["s_image_veto"] - r["tau_claim"])
        if b % 80 == 0:
            print(b, "/", len(ids), flush=True)
    cache.save_json(out, config.CACHE / "learned" / "veto.json")
