"""The captions that the plain chain with the witness works on: drafts and today's final captions of the development pictures -> output/witness/chain/items.json   CPU, no label"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "")]
import exam_judge as J  # noqa: E402
from lcr import cache, coco  # noqa: E402

coco.register(); J.source(True); D, C = {}, J.R.Y.C.words
for s in ("validation", "validation-git", "cocodev0", "cocodev1"):
    D[s] = {r["id"]: C(r["draft"]) for r in cache.load_json(J.R.Y.P / f"A_{s}_lcr4.json")}; D[s + "+lcr"] = {i: C(t) for i, t in J.R.rows(s)["system"].items()}
o = ROOT / "output/witness/chain"; o.mkdir(parents=True, exist_ok=True); cache.save_json(D, o / "items.json"); print({k: len(v) for k, v in D.items()}, "distinct", len({(i, t) for v in D.values() for i, t in v.items()}))
