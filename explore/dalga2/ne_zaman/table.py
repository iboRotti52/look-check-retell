"""The 13 signals of ilk_ilkeler/fault_eye.py for every judged COCO caption -> tmp/table.json (one row per caption, all its readings). CPU."""
import ast, math
from readings import *
import choose; from choose import Eyes, IDF, score, setup
src = (ROOT / "explore/genel/ilk_ilkeler/fault_eye.py").read_text(); fn = src[src.index("def feats"):src.index("X = {}")].replace("EY.setdefault(s, Eyes(s))", "s in EY or EY.__setitem__(s, Eyes(s))")
setup([Eyes(f"cocofit{k}") for k in range(3)]); EY = {}; exec(fn)
NAMES = "obj verb minuse meanuse minrel meanrel number oov len score thing content rel2".split()
D = {}
for r in readings():
    if r["id"].startswith("coco"): D.setdefault((r["id"], r["t"]), []).append({k: v for k, v in r.items() if k not in ("id", "t")})
rows = [dict(id=i, t=t, x=[float(v) for v in feats(i, t)], r=v) for (i, t), v in D.items()]; cache.save_json(rows, HERE / "tmp/table.json"); print(len(rows))
