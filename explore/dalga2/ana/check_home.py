"""The wired system on the rehearsal's stored parts: the judged captions, the size of every row, CIDEr. CPU."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "")]
import exam_judge as J  # noqa: E402
from lcr import cache, coco, data, metrics  # noqa: E402

coco.register(); J.source(True); n = J.R.Y.C.words; T = cache.load_json(HERE / "home_texts.json"); bad = 0
for s in ("validation", "validation-git"):
    raw = {r["id"]: r["draft"] for r in cache.load_json(J.R.Y.P / f"A_{s}_lcr4.json")}; R = J.R.rows(s); q = {k.split("|")[1]: v for k, v in T.items() if k.startswith(f"{s}:")}
    bad += sum(n(R["system"][i]) != v["both"] or n(R["one_eye"][i]) != v["LCR"] for i, v in q.items()) + sum(n(R["system"][i]) != n(R["one_eye"][i]) for i in raw if i not in q); print(s, "changed", {a: sum(n(c[i]) != n(raw[i]) for i in raw) for a, c in R.items()}); print("   system differs from pool in", sum(n(R["system"][i]) != n(R["pool"][i]) for i in raw), "from no_look in", sum(n(R["system"][i]) != n(R["no_look"][i]) for i in raw))
    r = {i: data.references(i) for i in raw}; print("   CIDEr", {a: round(metrics.caption_scores(c, r)["CIDEr"], 4) for a, c in dict(B0=raw, one_eye=R["one_eye"], system=R["system"], pool=R["pool"]).items()})
print(len(T), "judged captions,", bad, "different"); c = J.R.rows("cocodev0"); print("COCO rows", sorted(c), "| no second eye there:", "one_eye" not in c)
