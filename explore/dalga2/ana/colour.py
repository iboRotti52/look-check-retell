"""The colour question, asked as the person question is: of the colours that people would write here, how large is the share of the caption's colour? A rough look against the human captions (not a label). CPU, cocodev and cocofit."""
import collections
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "")]
import one_repair as O  # noqa: E402
from lcr import cache, coco  # noqa: E402

COL = ("red", "blue", "green", "yellow", "white", "black", "brown", "orange", "pink", "purple", "gray", "grey")


def share(eye, i, c):
    p = {w: float(eye.p[i][eye.at[w]]) for w in COL if w in eye.at}; s = sum(p.values()); r = max((w for w in p if w != c and {w, c} != {"gray", "grey"}), key=p.get); return p.get(c, 0) / s, r, p[r] / s, p[r]


if __name__ == "__main__":
    coco.register(); T = collections.defaultdict(lambda: [0, 0, 0]); ex = collections.defaultdict(list); n = collections.Counter()
    for s in ("cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git", "cocofit0", "cocofit1", "cocofit2"):
        eye = O.VS.Eye(s.split("-")[0]); K, _ = O.doubts(s)
        for r in cache.load_json(O.Y.P / f"A_{s}_lcr4.json"):
            ws = O.C.words(r["draft"]).split(); at = [w for w in ws if w in COL]
            if r["id"] in K or len(at) != 1:
                continue
            n["one colour"] += 1; a, rv, b, use = share(eye, r["id"], at[0]); tier = "<.05" if a < .05 else "<.1" if a < .1 else "<.2" if a < .2 else None
            if tier is None or b < .5 or use < .1:
                continue
            c = [set(re.findall("[a-z]+", x.lower())) for x in coco.row(r["id"])["captions"]]; own, riv = sum(at[0] in x for x in c), sum(rv in x for x in c); T[tier][0 if riv > own else 1 if riv < own else 2] += 1; ex[tier].append((at[0], rv, round(a, 2), round(b, 2), r["draft"], own, riv))
    print(dict(n))
    for t in ("<.05", "<.1", "<.2"):
        print(t, "people write the rival more / less / same", T[t]); [print("    ", e) for e in ex[t][::max(len(ex[t]) // 6, 1)][:7]]
