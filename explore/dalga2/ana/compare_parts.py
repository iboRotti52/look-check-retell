"""Rows rebuilt from the stored parts of two rehearsals of the same pictures.   python compare_parts.py OLD NEW  (folders under output/)  CPU"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "")]
import lcr_rows as R  # noqa: E402
from lcr import cache, coco, config  # noqa: E402
import own_data  # noqa: E402

coco.register(); n = R.Y.C.words; A = {}
for d in sys.argv[1:3]:
    config.CACHE = ROOT / "output" / d / "data/cache"; R.Y.P, R.Y.OUT = config.CACHE / "pipeline", ROOT / "output" / d / "explore/combined/out"; own_data.OUT, own_data.EYE = R.Y.OUT, config.CACHE / "learned/own"
    A[d] = {s: (R.rows(s), {r["id"]: r["draft"] for r in cache.load_json(R.Y.P / f"A_{s}_lcr4.json")}) for s in ("validation", "validation-git")}
o, w = (A[d] for d in sys.argv[1:3])
for s in o:
    (a, x), (b, y) = o[s], w[s]; print(s, "drafts different", sum(n(x[i]) != n(y[i]) for i in x), "| rows different", {k: sum(n(a[k][i]) != n(b[k][i]) for i in x) for k in a}, "| changed by the system", sum(n(a["system"][i]) != n(x[i]) for i in x), "->", sum(n(b["system"][i]) != n(y[i]) for i in x))
    for i in [i for i in x if n(a["system"][i]) != n(b["system"][i])][:8]:
        print("   ", i[-4:], "|", x[i], "|", a["system"][i], "|", b["system"][i])
