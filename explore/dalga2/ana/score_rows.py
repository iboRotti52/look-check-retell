"""U, CHAIR_i and CIDEr of stored rows on cocodev.   python score_rows.py rows.json  -> score_rows.json"""
import json
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/combined", "", "scripts")]
import compare as C  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

coco.register(); Q = json.load(open(sys.argv[1])); m_ = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="x")["score_captions"]; out = {}
for name, stems in dict(ours=("cocodev0", "cocodev1"), GIT=("cocodev0-git", "cocodev1-git")).items():
    raw = {r["id"]: r["draft"] for s in stems for r in cache.load_json(config.CACHE / f"pipeline/A_{s}_lcr4.json")}; M = {i: coco.row(i) for i in raw}; R = {a: {i: t for s in stems for i, t in Q[s][a].items()} for a in Q[stems[0]]}; x = {a: ev(c, raw, M, m_) for a, c in R.items()}; u = {a: C.utility(v) for a, v in x.items()}; k = np.random.default_rng(415).integers(0, len(raw), (2000, len(raw))); ci = lambda d: [round(float(d.mean()), 2), *np.quantile(d[k].mean(1), [.025, .975]).round(2).tolist()]
    out[name] = {a: dict(U=ci(u[a]), system_minus_this=ci(u["system"] - u[a]), CHAIR_i=round(float(100 * v[:, 2].sum() / v[:, 1].sum()), 2), CIDEr=round(float(v[:, 0].mean()), 4), removed=v[:, 7:9].sum(0).astype(int).tolist(), added=v[:, 9:11].sum(0).astype(int).tolist()) for a, v in x.items()}
    [print(name, a.ljust(10), r) for a, r in out[name].items()]
(HERE / "score_rows.json").write_text(json.dumps(out, indent=1))
