"""Two questions that the stored eyes of eye_curve.py (COCO labels) can answer for Flickr8k. CPU -> out/few.json
1. How many labelled pictures of a thing are enough? Quality per object against the number of its training pictures.
2. Does a trained eye also need its base rate taken out? AUROC on the 9,695 COCO claims, as it is and minus the logit of the object's mean belief over the images of the split (no label)."""
import numpy as np

import count_things as K
import eye_curve as C
import nouns as N
from lcr import cache, chair, coco, config
from label_pilot import auc

coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); truth, R = {}, dict(positives={}, base={})


def true(i):
    if i not in truth:
        m = coco.row(i); truth[i] = metric.ground_truth(m["objects"], m["captions"])
    return truth[i]


ALL = {s: [r for f in (f"A_{s}_lcr4.json", f"A_{s}-git_lcr4.json") if (config.CACHE / "pipeline" / f).exists() and ("dev" in s or "git" not in f) for r in cache.load_json(config.CACHE / "pipeline" / f)] for s in C.SPLITS}; pairs = []
for arm, size in (("zero", 0), ("n1000", 1000), ("n1000s1", 1000), ("n1000s2", 1000), ("n4000", 4000), ("n4000s1", 4000), ("n4000s2", 4000), ("n16000", 16000), ("all", 78783)):
    X, rows = {}, []
    for s in C.SPLITS:
        z = np.load(C.STORE / f"{arm}_{s}.npz" if arm != "all" else config.CACHE / f"learned/tag_{s}.npz"); names = list(map(str, z["names"])); X[s] = (list(map(str, z["ids"])), z["logits"].astype(np.float64))
    ids = [i for s in C.SPLITS for i in X[s][0]]; L = np.concatenate([X[s][1] for s in C.SPLITS]); at = {i: k for k, i in enumerate(ids)}; Y = np.array([[n in true(i) for n in names] for i in ids]); p = 1 / (1 + np.exp(-L)); base = np.log(p.mean(0) / (1 - p.mean(0)))
    c = [(at[r["id"]], names.index(o), o not in true(r["id"])) for s in C.SPLITS for r in ALL[s] for o in sorted(set(metric.mentions(r["draft"])) - {"orange"})]; i, k, bad = (np.array(v) for v in zip(*c)); R["base"][arm] = dict(claims=len(c), wrong=int(bad.sum()), as_it_is=round(auc(L[i, k], bad), 4), base_out=round(auc(L[i, k] - base[k], bad), 4), half=round(auc(L[i, k] - base[k] / 2, bad), 4)); print(arm, R["base"][arm], flush=True)
    if size:
        pairs += [(size * Y[:, j].mean(), auc(L[:, j], ~Y[:, j]), size) for j in range(len(names)) if Y[:, j].sum() >= 15]
P = np.array(pairs)
for a, b in ((0, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 200), (200, 500), (500, 10**6)):
    for size in (1000, 4000, 0):
        q = P[(P[:, 0] >= a) & (P[:, 0] < b) & ((P[:, 2] == size) | (size == 0))]
        if len(q):
            R["positives"][f"{a}-{b}" + (f", {size} images" if size else "")] = dict(objects=len(q), auroc_images_median=round(float(np.median(q[:, 1])), 3), lowest_tenth=round(float(np.quantile(q[:, 1], .1)), 3))
[print(k, v) for k, v in R["positives"].items()]
T = cache.load_json(N.HERE / "out/counts.json")["things"]; per = cache.load_json(N.HERE / "out/counts.json")["B"]["per_thing"]; total = sum(sum(v.values()) for v in per.values()); R["Flickr8k"] = {f"said by two or more in at least {t} pictures": dict(things=sum(v["said_by_two"] >= t for v in T.values()), of=len(T), share_of_our_claims=round(sum(sum(per.get(n, {}).values()) for n, v in T.items() if v["said_by_two"] >= t) / total, 3)) for t in (20, 50, 100, 200)}; [print(k, v) for k, v in R["Flickr8k"].items()]; cache.save_json(R, N.HERE / "out/few.json")
