"""The noise of the teacher on 3,000 cocofit images: how often do people leave a true word out, and do our final captions agree? No labels of the exam. -> noise.json"""
from collections import Counter

import numpy as np

import signals as S
import verbs as V
import words as W
from lcr import cache, coco

coco.register(); F, m = W.finals("beam"); R = {}; say = {i: [{a["lemma"] for a in W.actions(t)} for t in coco.row(i)["captions"]] for i in F}
use = [(v, sum(bool(S.kin(v) & q) for q in s)) for i, s in say.items() for v in set().union(*s)]; R["a verb said by one human is said (or a kin) by how many of the other four, mean share"] = round(float(np.mean([(n - 1) / 4 for v, n in use for _ in range(1)])), 3)
for v in ("stand", "sit", "hold", "ride", "play", "ski", "surf", "fly", "eat", "walk", "park", "drive", "look", "graze"):
    q = [np.mean([bool(S.kin(v) & x) for x in s]) for s in say.values() if sum(bool(S.kin(v) & x) for x in s) >= 2]; R[f"{v}: when two or more say it, share who say it"] = [round(float(np.mean(q)), 2), len(q)]
A = [(a["lemma"], i) for i, t in F.items() for a in W.actions(t)]; n = [sum(bool(S.kin(v) & q) for q in say[i]) for v, i in A]; riv = [sum(bool(V.rivals(v) & q) and not S.kin(v) & q for q in say[i]) for v, i in A]; R["our verbs"] = dict(n=len(A), said_by_nobody=round(float(np.mean(np.array(n) == 0)), 3), nobody_and_two_say_a_rival=round(float(np.mean((np.array(n) == 0) & (np.array(riv) >= 2))), 3))
H, crowd = S.boxes(F); K = {}
for i, t in F.items():
    for c, v in W.counts(t, m).items():
        a = [b[2] * b[3] for b in H[i].get(c, [])]
        if a:
            for r in (0, .2):
                k = sum(x >= r * max(a) for x in a); K.setdefault((S.says(v), r), []).append(S.fits(v, k) or bool(v[1] and (i, c) in crowd))
R["our number disagrees with the human boxes (all / at least .2 of the largest)"] = {str(b): [round(1 - float(np.mean(K[b, 0])), 3), round(1 - float(np.mean(K[b, .2])), 3), len(K[b, 0])] for b in (1, 2, 3, 4, "many")}; al = [x for (b, r), q in K.items() if r == .2 for x in q]; R["all numbers disagree (.2)"] = [round(1 - float(np.mean(al)), 3), len(al)]
for k, v in R.items():
    print(k, v)
cache.save_json(R, S.HERE_JSON.parent / "noise.json")
