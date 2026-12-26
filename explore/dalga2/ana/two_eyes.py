"""Which Flickr8k-only Check gets the row in the final: version 1 (COCO's 80 objects) or version 2 (96 words of Flickr8k's own)? Flickr8k validation, ours and GIT, object step of both; every caption on which they differ.   python two_eyes.py -> output/judge/final_two_eyes"""
import collections
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "")]
import eye_system as Y  # noqa: E402
import judge_distinct as J  # noqa: E402
import named  # noqa: E402
from lcr import cache, config  # noqa: E402

n, C = Y.C.words, config.CACHE / "learned/curve"; Y.P = ROOT / "output/reh_exam/data/cache/pipeline"; named.fetch = lambda ids: None; T = {}


def caps(d, s):
    Y.OUT = d; return Y.captions(s)["system"], cache.load_json(d / f"sys_{s}.json")["doubted"]


for s in ("validation", "validation-git"):
    raw = {r["id"]: r["draft"] for r in cache.load_json(Y.P / f"A_{s}_lcr4.json")}; (a, da), (b, db) = caps(C / "out_flickr", s), caps(C / "out_fliceye_v2", s); q = {i: dict(B0=n(raw[i]), v1=n(a[i]), v2=n(b[i])) for i in raw if n(a[i]) != n(b[i])}; T |= {f"{s}|{i}": t for i, t in q.items()}
    print(s, "doubted v1", len(da), "v2", len(db), "both", len(set(da) & set(db)), "same word", sum(da[i]["word"] == db[i]["word"] for i in set(da) & set(db)), "| changed v1", sum(n(a[i]) != n(raw[i]) for i in raw), "v2", sum(n(b[i]) != n(raw[i]) for i in raw), "| differ", len(q)); print("  v2 words", collections.Counter(v["word"] for v in db.values()).most_common(16))
p = HERE / "two_eyes_texts.json"; cache.save_json(T, p)
for k, t in list(T.items())[::max(len(T) // 14, 1)]:
    print(k.split("_")[-1], "|", t["B0"], "| v1:", t["v1"] if t["v1"] != t["B0"] else "=", "| v2:", t["v2"] if t["v2"] != t["B0"] else "=")
if len(sys.argv) > 1:
    J.make("final_two_eyes", str(p), "B0", "v1", "v2")
