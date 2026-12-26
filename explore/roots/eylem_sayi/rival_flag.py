"""Exam: is silence of the humans evidence, or only a rival verb? (rival groups of verbs.py, written after a first look at the exam) -> rival_flag.json"""
import numpy as np

import signals as S
import verbs as V
import words as W
from lcr import cache, coco

coco.register(); E = [e for e in cache.load_json(S.HERE_JSON)["items"] if e["label"] != "unclear" and e["kind"] == "action"]; y = [e["label"] == "right" for e in E]; R = {}; n, r, k = [], [], []
for e in E:
    v = W.lemma(e["word"]); q = [{a["lemma"] for a in W.actions(t)} for t in coco.row(e["image"])["captions"]]; n.append(sum(bool(S.kin(v) & x) for x in q)); r.append(sum(bool(V.rivals(v) & x) and not S.kin(v) & x for x in q)); k.append(sum(bool(x) for x in q))
n, r, k = map(np.array, (n, r, k)); S.flag("nobody says it", n == 0, y, R); S.flag("nobody says it, nobody says a rival", (n == 0) & (r == 0), y, R)
for t in (1, 2, 3):
    S.flag(f"nobody says it, {t} or more say a rival", (n == 0) & (r >= t), y, R)
S.show("share of kin among kin + rival (silence ignored)", np.where(n + r > 0, (n + .5) / (n + r + 1), .5), y, [e["image"] for e in E], R); S.show("kin minus rival", n - r, y, [e["image"] for e in E], R); S.show("kin", n, y, [e["image"] for e in E], R); cache.save_json(R, S.HERE_JSON.parent / "rival_flag.json")
[print(e["label"], n[j], r[j], e["phrase"]) for j, e in enumerate(E) if n[j] == 0 and r[j] >= 2]
