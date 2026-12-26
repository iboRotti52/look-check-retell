"""Compact label entry -> CSV. Line: item best [w=word,word] [f=letters] [b=letters] [u]. A wrong word applies to every caption of the item containing it."""
import csv, json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
def write(name, who, text, out, expect=None):
    T = {t["item"]: t["captions"] for t in json.load(open(R / f"output/judge/{name}/items.json"))}; rows = []; seen = set()
    for ln in text.strip().splitlines():
        p = ln.split(); i = p[0]; o = dict(x.split("=") for x in p[2:] if "=" in x); assert i in T and i not in seen, ln; seen.add(i); hit = set()
        for l, c in zip("abcdefghij", T[i]):
            w = [x for x in c.split() if x in o.get("w", "").split(",")]; hit |= set(w)
            rows.append([i, who, l, " ".join(w), int(l in o.get("b", "")), int(l in o.get("f", "")), int(l in p[1]), int("u" in p[2:])])
        assert hit == set(filter(None, o.get("w", "").split(","))), ln; assert all(x in "abcdefghij"[:len(T[i])] for x in p[1]), ln
    assert seen == (expect or set(T)), sorted((expect or set(T)) ^ seen)
    out = R / f"output/judge/{name}/{out}"; assert not out.exists(), "labels are never overwritten"
    with open(out, "w", newline="") as f: w = csv.writer(f); w.writerow("item annotator caption wrong_words broken false_statement best unsure".split()); w.writerows(rows)
    print(len(seen), "items saved")
