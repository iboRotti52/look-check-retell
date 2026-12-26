"""Sheets for the blind fault count on Flickr8k validation: random images + every other image whose caption the system changed.

    LCR_DEVICE=cpu .venv/bin/python explore/flickr/olcum/sample.py      # -> output/judge/flickr_olcum/{sheets,key.json}, out/texts.json, out/sample.json
Then: bash explore/learned/astra_judge.sh flickr_olcum 5 explore/learned/FAULTS.md
"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/learned"), str(ROOT / "explore/combined"), str(ROOT)]
import judge_distinct as J  # noqa: E402
import lcr_rows as R  # noqa: E402
import named  # noqa: E402
from lcr import cache, config  # noqa: E402

R.Y.OUT, R.Y.P = (config.ROOT / "output/reh_exam" / p for p in ("explore/combined/out", "data/cache/pipeline")); named.fetch = lambda ids: None; n = R.Y.C.words
raw, rows = {x["id"]: x["draft"] for x in cache.load_json(R.Y.P / "A_validation_lcr4.json")}, R.rows("validation")
T = {i: {a: n(c[i]) for a, c in dict(B0=raw, LCR=rows["system"], **{a: rows[a] for a in rows if a != "system"}).items()} for i in sorted(raw)}
changed = [i for i in T if T[i]["B0"] != T[i]["LCR"]]; ids = sorted(T); order = [ids[k] for k in np.random.default_rng(2026).permutation(len(ids))]; N = max(k for k in range(151) if len({*order[:k], *changed}) <= 200); rnd = sorted(order[:N]); take = sorted({*rnd, *changed})      # the longest start of one random order that fits into 200 images
print(len(T), "images,", len(changed), "changed,", len(set(rnd) & set(changed)), "of them in the random", N, "; sheets show", len(take)); assert len(take) <= 200
cache.save_json(T, HERE / "out/texts.json"); cache.save_json(dict(random=rnd, changed=changed), HERE / "out/sample.json"); cache.save_json({i: {a: T[i][a] for a in ("B0", "LCR")} for i in take}, HERE / "out/judge_texts.json")
J.make("all_flickr_olcum_tmp", str(HERE / "out/judge_texts.json"), "B0", "LCR"); D = config.ROOT / "output/judge"; os.rename(D / "all_flickr_olcum_tmp", D / "flickr_olcum")      # "all...": every image, also where both captions agree
