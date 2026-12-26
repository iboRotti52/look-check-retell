"""The Flickr8k rehearsal of the two-eyed system against the rows rebuilt on the Mac from the earlier rehearsal.   python check_flickr_rehearsal.py FOLDER"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; NEW = Path(sys.argv[1]).resolve(); sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "")]
import exam_judge as J  # noqa: E402
from lcr import cache, coco  # noqa: E402

coco.register(); J.source(True); n = J.R.Y.C.words
for s in ("validation", "validation-git"):
    old = J.R.rows(s); got = json.loads((NEW / f"data/cache/pipeline/lcr_exam_flickr_{s}_captions.json").read_text()); raw = {r["id"]: r["draft"] for r in cache.load_json(J.R.Y.P / f"A_{s}_lcr4.json")}; got = got.get("captions", got); name = lambda a: "LCR" if a == "system" else f"LCR@{a}"
    print(s, "| rows:", sorted(got)); print("   different from the Mac:", {a: sum(n(got[name(a)][i]) != n(c[i]) for i in raw) for a, c in old.items() if name(a) in got}, "| missing:", [a for a in old if name(a) not in got]); print("   ", json.dumps(json.loads((NEW / f"results/lcr_exam_flickr_{s}.json").read_text()))[:900])
