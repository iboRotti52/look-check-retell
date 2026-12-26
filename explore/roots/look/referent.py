"""Candidate a: WHICH of several does the caption mean? -> referent.json
Proxy truth without people: "a man ... riding/holding/... a horse" in a picture with two or more human person boxes. The man who is meant is the person box that touches the horse's human box
(the most covered / nearest one); only pictures where that is clear (best touch >= .3 of the smaller box, second at most half of it) count. The decisive cases are those where he is not the biggest person.

    python explore/roots/look/referent.py
"""
from base import *
import re

VERB = r"(riding|rides|ride|rid|holding|holds|on|using|uses|throwing|throws|catching|catches|swinging|swings|eating|eats|carrying|carries|flying|hitting|hits|kicking|kicks|with|sitting on|sits on|talking on|driving|playing|jumping|petting|feeding|walking)"
T, D, sup = table(); rows = []


def small(p, o):
    i, a, b = both([p], [o]); return float((i / np.minimum(a, b))[0, 0])


for t in T:
    if t["o"] != "person" or not t["reg"]:
        continue
    d = D[t["src"], t["id"]]; P = [b for k, _, b in d["human"] if k == "person"]; mine = [x for x in T if x["id"] == t["id"] and x["src"] == t["src"]]; txt = C_words = " ".join(metric.singular(w) if False else w for w in d["draft"].lower().split()); start = txt.find(t["word"])
    if len(P) < 2 or t["word"].endswith("s") or t["word"] in ("people", "men", "women", "children", "group", "crowd") or not re.search(r"\b(a|the|one|another|young|little|old|small)\b", txt[:start + 1]):
        continue
    for x in mine:
        if x["o"] == "person" or not x["right"] or x["pos"] < t["pos"] or not re.search(r"\b" + VERB + r"\b", txt[start:txt.find(x["word"])]):
            continue
        O = [b for k, _, b in d["human"] if k == x["o"]]
        if len(O) != 1 or [1 for q in mine if q["o"] == "person" and t["pos"] < q["pos"] < x["pos"]]:
            continue
        s = np.array([small(p, O[0]) for p in P]); k = int(s.argmax()); s2 = np.sort(s)[-2]
        if s[k] < .3 or s2 > s[k] / 2:
            continue
        area = np.array([(b[2] - b[0]) * (b[3] - b[1]) for b in P]); hit = lambda b: float(iou([b], P)[0].argmax() == k and iou([b], P)[0].max() >= .3); reg = [q[0] for q in t["reg"]]
        best3 = max(reg, key=lambda b: iou([b], P)[0].max()); q0 = np.asarray(x["reg"][0][0]) if x["reg"] else None; near = P[int(np.argmax([small(p, q0) for p in P]))] if q0 is not None else P[0]
        rows.append(dict(id=t["id"], src=t["src"], draft=d["draft"], word=t["word"], obj=x["o"], n=len(P), big_is_he=bool(area.argmax() == k), look=hit(reg[0]), look3=float(any(hit(b) for b in reg)), biggest=float(area.argmax() == k), detector=hit(t["det"]), chance=1 / len(P), object_detector=float(P.index(near) == k) if False else float(np.argmax([small(p, x["det"]) for p in P]) == k), pbox=P[k], reg=reg[0], big=P[int(area.argmax())]))
        break
R = {}; rng = np.random.default_rng(415)
for name, S in (("all", rows), ("he is not the biggest", [r for r in rows if not r["big_is_he"]])):
    ids = np.array([r["id"] for r in S]); u = np.unique(ids); pos = {i: np.flatnonzero(ids == i) for i in u}; bs = [np.concatenate([pos[i] for i in rng.choice(u, len(u))]) for _ in range(2000)]; v = {k: np.array([r[k] for r in S]) for k in ("look", "look3", "biggest", "detector", "object_detector", "chance")}
    R[name] = dict(phrases=len(S), pictures=len(u), **{k: round(float(a.mean()), 3) for k, a in v.items()}, **{f"look - {k}": [round(float((v["look"] - v[k]).mean()), 3), *np.quantile([(v["look"] - v[k])[b].mean() for b in bs], [.025, .975]).round(3).tolist()] for k in ("biggest", "detector", "object_detector", "chance")}); print(name, R[name])
R["beam"] = dict(phrases=sum(r["src"] == "beam" for r in rows), not_biggest=sum(r["src"] == "beam" and not r["big_is_he"] for r in rows)); print(R["beam"]); cache.save_json(dict(R, rows=rows), Path(__file__).parent / "referent.json")
[print(r["id"], r["look"], r["detector"], r["draft"]) for r in rows if not r["big_is_he"] and r["src"] == "beam"]
