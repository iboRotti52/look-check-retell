"""Do five human captions contradict the words that a judge calls wrong? The ceiling of any eye taught by such contradictions.   python oracle.py   CPU
Random fault rounds (Flickr8k validation, COCO cocodev). For a word of the caption with a closed set of rivals (colour of a named thing, number, person, action): contradicted = some human writes a rival for it and none writes the word."""
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/roots/eylem_sayi", "explore/learned", "explore/combined", "")]
import verbs as V  # noqa: E402
import words as W  # noqa: E402
from lcr import coco, data  # noqa: E402

coco.register(); COLOURS = {"red", "blue", "green", "yellow", "orange", "pink", "purple", "black", "white", "brown", "gray", "grey", "tan", "gold", "silver"}; SAME = {"grey": "gray", "tan": "brown", "gold": "yellow", "silver": "gray"}; c_ = lambda w: SAME.get(w, w); NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "couple": 2, "pair": 2, "three": 3, "four": 4, "five": 5, "several": 9, "group": 9, "many": 9, "crowd": 9}; toks = lambda t: re.findall(r"[a-z]+", t.lower())


def coloured(t):
    """{(colour, noun)}: the noun that follows a colour, over "and" and other colours"""
    w, out = toks(t), set()
    for k, x in enumerate(w):
        if x in COLOURS:
            j = k + 1
            while j < len(w) and (w[j] in COLOURS or w[j] == "and"):
                j += 1
            if j < len(w):
                out.add((c_(x), re.sub(r"s$", "", w[j])))
    return out


def counted(t):
    w = toks(t); return {(NUM[x], re.sub(r"(s|es)$", "", y)) for x, y in zip(w, w[1:]) if x in ("two", "three", "four", "five")}


def contradictions(t, H):
    q = set(); hc = [coloured(h) for h in H]
    for c, n in coloured(t):
        said = {a for h in hc for a, m in h if m == n}
        if said and c not in said:
            q.add("attribute")
    for k, n in counted(t):
        said = {a for h in H for a, m in counted(h)}
        if said and k not in said:
            q.add("count")
    acts = [{a["lemma"] for a in W.actions(h)} for h in H]
    for a in W.actions(t):
        kin = V.S.kin(a["lemma"]) if hasattr(V, "S") else {a["lemma"]}
        if not any(kin & x for x in acts) and sum(bool(V.rivals(a["lemma"]) & x) for x in acts) >= 2:
            q.add("action")
    return q


for name, tags in dict(Flickr8k=("all_rehearse_flickr_beam_faults", "old_random_rehearse_flickr_beam_faults"), COCO=("final_faults_coco", "final_census")).items():
    seen = {}
    for t in tags:
        p = ROOT / f"output/judge/{t}"; lab = p.with_name(f"{t}_view") / "labels.json"
        if not (p / "key.json").exists() or not lab.exists():
            print("no", t); continue
        L = json.loads(lab.read_text())
        for m, k in enumerate(json.loads((p / "key.json").read_text())["items"]):
            for x, text in k["printed"].items():
                seen.setdefault((k["id"], text), {f for f, v in L[str(m + 1)][x].items() if v})
    T = {q: (f, contradictions(q[1], data.references(q[0]))) for q, f in seen.items()}; print(name, len(T), "captions")
    for f in ("attribute", "count", "action"):
        c, y = [f in v[1] for v in T.values()], [f in v[0] for v in T.values()]; tp = sum(a and b for a, b in zip(c, y)); print(f"   {f}: judged wrong {sum(y)}, contradicted by the humans {sum(c)}, both {tp} -> precision {tp / max(sum(c), 1):.2f}, recall {tp / max(sum(y), 1):.2f}")
    [print("      ", sorted(v[0]), sorted(v[1]), q[1]) for q, v in list(T.items()) if v[1]][:0]
