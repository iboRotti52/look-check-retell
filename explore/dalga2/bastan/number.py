"""Q3: "of the people who speak of the number, how many say yours?" from the stored word eye. AUROC on the stored AI-read number claims (cocofit). CPU"""
import sys, collections
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/genel/ilk_ilkeler")]
from pool import *
HERE = Path(__file__).resolve().parent
from sklearn.metrics import roc_auc_score as auc
E = {f"cocofit{k}": Eyes(f"cocofit{k}") for k in range(3)}; at = next(iter(E.values())).at; NUM = [w for w in ("one", "two", "three", "four", "five", "six", "several", "many", "group", "couple", "bunch", "row", "crowd", "herd", "flock") if w in at]; print(NUM)
items = [e for e in cache.load_json(ROOT / "explore/roots/eylem_sayi/exam.json")["items"] if e["kind"] == "count" and e["label"] != "unclear"]; rows = []
SAME = {"couple": {"two", "couple"}, "two": {"two", "couple"}}
for e in items:
    v = E[e["image"].split("_")[0]].w[e["image"]]; ws = e["word"].split(); mine = next((w for w in ws if w in NUM), None)
    if mine is None: continue
    s = sum(v[at[w]] for w in SAME.get(mine, {mine}) if w in at); rows.append((mine, e["label"] == "wrong", s, s / sum(v[at[w]] for w in NUM), e["source"]))
print(collections.Counter((r[0], r[1]) for r in rows)); y = np.array([r[1] for r in rows]); print("said number words", len(y), "wrong", y.sum(), "| AUROC absolute share", round(auc(y, [-r[2] for r in rows]), 3), "| share of the speakers", round(auc(y, [-r[3] for r in rows]), 3))
t = [r for r in rows if r[0] == "two"]; print("two only", len(t), sum(r[1] for r in t), round(auc([r[1] for r in t], [-r[3] for r in t]), 3)); b = np.random.default_rng(415); q = [auc(y[k], -np.array([r[3] for r in rows])[k]) for k in (b.integers(0, len(y), len(y)) for _ in range(2000)) if 0 < y[k].sum() < len(k)]; print("95%", np.quantile(q, [.025, .975]).round(2))
# the 200 random cocodev captions, read once; the claim is wrong if the blind reader found a count fault in the caption
K = cache.load_json(ROOT / "output/judge/all_random/key.json")["items"]; J = cache.load_json(ROOT / "output/judge/all_random/labels.json"); D = {s: Eyes(s) for s in ("cocodev0", "cocodev1")}; r2 = []
for n, k in enumerate(K):
    t = norm(k["LCR"]); mine = next((w for w in t.split() if w in NUM and w != "one"), None); f = J[str(n + 1)][k["letters"]["LCR"]]["count"]
    if mine: v = D[k["id"].split("_")[0]].w[k["id"]]; s = sum(v[at[w]] for w in SAME.get(mine, {mine}) if w in at); r2.append((bool(f), s, s / sum(v[at[w]] for w in NUM), t))
y = [r[0] for r in r2]; print("200 random:", len(y), "captions with a number word, faulty", sum(y), "of all count faults", sum(J[str(n + 1)][k["letters"]["LCR"]]["count"] for n, k in enumerate(K)), "| AUROC absolute", round(auc(y, [-r[1] for r in r2]), 3), "share", round(auc(y, [-r[2] for r in r2]), 3))
for r in sorted(r2, key=lambda r: r[2])[:14]: print("  ", "FAULT" if r[0] else "ok   ", round(r[2], 2), r[3])
