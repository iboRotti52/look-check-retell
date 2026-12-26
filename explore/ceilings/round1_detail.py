import sys; sys.path.insert(0, "explore/ceilings")
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()): from round1 import *
from collections import Counter
for s in KEY["sampled"]:
    c = Counter()
    for k in KEY["key"]:
        if s not in k["sample"]: continue
        i, r, o = k["item"], k["shown"][KEY["ref"]], k["shown"][s]; ca, cb = T[i]["abc".index(r)], T[i]["abc".index(o)]; wa = set(A[i, r]["wrong_words"].split()); x, y = objs(ca), objs(cb)
        gone = [(q, w) for q, w in x.items() if q not in y]
        for q, w in gone: c["clothing" if q in CL else "other", "wrong" if w in wa else "correct"] += 1
        if s == "S-s4" or any(w in wa for _, w in gone) or A[i, o]["broken"] == "1": print(s, i, "seen" if rec[i] else "new", "|", ca, "=>", cb, "| gone", gone, "wrong", wa, "unsure" if A[i, r]["unsure"] == "1" else "", "BROKEN" if A[i, o]["broken"] == "1" else "")
    print(s, dict(c), "\n")
# agreement with my own claim labels from the first audit (same images, other question format)
L = json.load(open("explore/ceilings/audit_labels.json")); ID = {k["id"]: k for k in KEY["key"]}; p = []
for l in L:
    if l["id"] in ID and l["label"] != "U":
        i = ID[l["id"]]["item"]; r = ID[l["id"]]["shown"][KEY["ref"]]; o = objs(T[i]["abc".index(r)])
        if l["cls"] in o: p.append((l["label"] == "W", o[l["cls"]] in A[i, r]["wrong_words"].split())); 
        if l["cls"] in o and p[-1][0] != p[-1][1]: print("changed my mind:", l["cls"], l["label"], T[i])
AB = {int(t.split(":")[0]): t.split(":")[1] for t in open("explore/ceilings/ab_score.py").read().split('L = """')[1].split('"""')[0].split()}; q = []
for n, k in enumerate(json.load(open("explore/ceilings/ab_key.json"))):
    if k["id"] in ID:
        i = ID[k["id"]]["item"]; r = ID[k["id"]]["shown"][KEY["ref"]]; q.append((int(AB[n].replace("B", "")[k["draft"]]) > 0, bool(A[i, r]["wrong_words"])))
        if q[-1][0] != q[-1][1]: print("changed my mind (draft has a wrong object):", q[-1], T[i])
for nm, z in (("claims, audit 1", p), ("drafts, audit 2", q)): x, y = zip(*z); print(nm, "n", len(z), "raw", round(np.mean([a == b for a, b in z]), 2), "kappa", round(cohen_kappa(list(map(str, x)), list(map(str, y))), 2))
