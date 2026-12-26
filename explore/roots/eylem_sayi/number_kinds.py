"""Which number edits help? By direction, with two referees that the rule does not see: human captions and human boxes (>= .15 of the largest). -> number_kinds.json"""
import numpy as np

import number as N
import signals as S
import words as W
from lcr import cache, coco

coco.register(); T = cache.load_json(N.HERE / "number_edits.json"); m = W.chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ids = {t["image"] for t in T}; H, crowd = S.boxes(ids); names = ("1", "2", "3", "many"); R = {}


def human(t, buckets):
    q = [N.bucket(q) in buckets or bool(q[1] and q[0] == 2 and set(buckets) & {1, 2, 3}) for x in coco.row(t["image"])["captions"] if (q := W.counts(x, m).get(t["cls"]))]; return np.mean(q) if q else np.nan


def boxes(t, buckets):
    a = [b[2] * b[3] for b in H[t["image"]].get(t["cls"], [])]
    return np.nan if not a or (t["image"], t["cls"]) in crowd else float(min(sum(x >= .15 * max(a) for x in a), 4) - 1 in buckets)


for K in (2, 3, 5):
    for src in ("beam", "n1"):
        E = N.chosen([t for t in T if t["source"] == src], K); G = {}
        for t in E:
            st = "plural" if len(N.allowed(t["stated"])) == 3 else names[N.allowed(t["stated"])[0]] if len(N.allowed(t["stated"])) == 1 else "many"; new = "1" if t["best"] == 0 else "more"
            G.setdefault((("person" if t["cls"] == "person" else "thing"), st, new), []).append(t)
        for k, q in sorted(G.items()):
            o = N.allowed; h = np.array([[human(t, o(t["stated"])), human(t, (t["best"],))] for t in q]); b = np.array([[boxes(t, o(t["stated"])), boxes(t, (t["best"],))] for t in q]); r = dict(n=len(q), human_old_new=np.nanmean(h, 0).round(2).tolist(), boxes_old_new=np.nanmean(b, 0).round(2).tolist()); R[f"K={K} {src} {' '.join(k)}"] = r
            if K == 3:
                print(src, k, r)
cache.save_json(R, N.HERE / "number_kinds.json")
