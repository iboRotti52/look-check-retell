"""Exam: how well is a wrong number seen, separately for "a" and "two"? And how many "two" would be raised. -> number_by_stated.json"""
import numpy as np

import number as N
import signals as S
import words as W
from lcr import cache, coco

coco.register(); m = W.chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); T = cache.load_json(N.HERE / "number_edits.json"); K = {(t["image"], t["source"], t["cls"]): t for t in T}; P = cache.load_json(N.HERE / "number_scores.json"); E = [e for e in cache.load_json(S.HERE_JSON)["items"] if e["label"] != "unclear" and e["kind"] == "count" and e["cls"]]; R = {}
for name, f in (("a", lambda v: not v[1] and v[0] == 1), ("two", lambda v: not v[1] and v[0] == 2), ("many / plural", lambda v: v[1])):
    q = [e for e in E if f(W.counts(e["caption"], m)[e["cls"]])]; y = [e["label"] == "right" for e in q]; img = [e["image"] for e in q]; hum = []
    for e in q:
        v = W.counts(e["caption"], m)[e["cls"]]; h = [N.bucket(x) in N.allowed(v) or bool(x[1] and x[0] == 2 and v[0] > 1) for t in coco.row(e["image"])["captions"] if (x := W.counts(t, m).get(e["cls"]))]; hum.append(np.mean(h) if h else np.nan)
    S.show(f"'{name}': five humans", hum, y, img, R); S.show(f"'{name}': boxes and the statement", [K[k]["p_stated"] if (k := (e["image"], e["source"], e["cls"])) in K else np.nan for e in q], y, img, R)
    for src in ("beam", "n1"):
        R[f"'{name}' {src} wrong"] = [sum(e["label"] == "wrong" for e in q if e["source"] == src), sum(e["source"] == src for e in q)]; print(name, src, R[f"'{name}' {src} wrong"])
for k in (.5, 1, 2, 3):
    R[f"two raised, K={k}"] = {s: [sum(t["source"] == s and t["stated"][:2] == [2, False] and max(t["p"][2:]) >= k * (t["p_stated"] + .01) for t in T), sum(t["source"] == s and t["stated"][:2] == [2, False] for t in T)] for s in ("beam", "n1")}; print(k, R[f"two raised, K={k}"])
two = [(e, K[e["image"], e["source"], e["cls"]]) for e in E if (e["image"], e["source"], e["cls"]) in K and K[e["image"], e["source"], e["cls"]]["stated"][:2] == [2, False]]
for k in (.25, .5, 1, 2, 3):
    S.flag(f"exam: 'two' and more is {k} times likelier", [max(t["p"][2:]) >= k * (t["p_stated"] + .01) for _, t in two], [e["label"] == "right" for e, _ in two], R)
cache.save_json(R, N.HERE / "number_by_stated.json")
