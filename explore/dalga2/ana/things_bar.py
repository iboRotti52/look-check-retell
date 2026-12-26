"""When should Check speak about the 96 things? The eye taught by Flickr8k (fliceye v2) against the settled answers of a blind reader on 159 kept half-B pictures, weighted to all claims of the 500 kept pictures.  CPU"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/flickr/check", "explore/learned", "")]
import count_things as K  # noqa: E402
import fliceye as F  # noqa: E402
import thing_reader as X  # noqa: E402

COCO = {"dog", "cat", "horse", "cow", "sheep", "bird", "bicycle", "motorcycle", "skateboard", "car", "truck", "bus", "train", "surfboard", "snowboard", "ski", "boat", "ball", "frisbee", "bench", "chair", "couch", "bed", "table", "umbrella", "phone", "bag"}
L, (w, b), keep = F.read("v2", "B"), F.belief("v2"), set(X.held()); sig = lambda v: 1 / (1 + np.exp(-v)); Q, A = json.loads((X.OUT / "key.json").read_text()), json.loads((X.OUT / "labels.json").read_text()); rows = []
for m, q in enumerate(Q):
    for n, c in enumerate(q["claims"]):
        a = A[str(m + 1)][chr(65 + n)]
        if a in ("yes", "no") and c["thing"] not in F.PEOPLE:
            rows.append((q["id"], c["thing"], c["answer"] == "said", sig(w * L[q["id"]][c["thing"]] + b), a == "no", c["word"]))
allc = [(n, a == "said", sig(w * L[i][n] + b)) for i, n, a, *_ in K.claims_of("B") if i in keep and n not in F.PEOPLE]; N, S = collections.Counter(x[1] for x in allc), collections.Counter(r[2] for r in rows); wt = {k: N[k] / S[k] for k in (True, False)}; print("claims about things in the 500 pictures", dict(N), "| read", dict(S), "absent", sum(r[4] for r in rows))
for name, f in (("all things", lambda t: True), ("not in COCO", lambda t: t not in COCO), ("in COCO", lambda t: t in COCO)):
    R = [r for r in rows if f(r[1])]; s, y, v = np.array([r[3] for r in R]), np.array([r[4] for r in R]), np.array([wt[r[2]] for r in R]); pairs = v[y][:, None] * v[~y][None]; print(name, len(R), "absent", int(y.sum()), "AUROC", round(float((pairs * ((s[y][:, None] < s[~y][None]) + .5 * (s[y][:, None] == s[~y][None]))).sum() / pairs.sum()), 3))
    for t in (.5, .6, .65, .7, .75, .8, .85, .9):
        d = s < t; print(f"   P(there) < {t}: read {int(d.sum())}, absent {int((d & y).sum())} | weighted precision {(v * (d & y)).sum() / max((v * d).sum(), 1e-9):.2f}, recall {(v * (d & y)).sum() / (v * y).sum():.2f} | doubts per 1,000 captions {2 * sum(p < t for n, _, p in allc if f(n))}")
print("the least believed:"); [print("  ", round(r[3], 2), "ABSENT" if r[4] else "there", r[1], "said" if r[2] else "unsaid") for r in sorted(rows, key=lambda r: r[3])[:30]]
