"""One word about one person, decided by the trained word eye on that person alone (protocol, "soran göz değişirse").   python person_eye_repair.py sheets | read   CPU"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(HERE), str(ROOT / "explore/learned"), str(ROOT / "explore/combined"), str(ROOT)]
import person_word as W  # noqa: E402
import person_word_repair as P  # noqa: E402
from lcr import cache  # noqa: E402

COLOURS = ("red", "blue", "green", "yellow", "orange", "pink", "purple", "black", "white", "brown", "gray")


def edits():
    z = np.load(P.OUT / "persons_eye.npz"); at = {str(n): k for k, n in enumerate(z["names"])}; X = {str(i): 1 / (1 + np.exp(-x.astype(float))) for i, x in zip(z["ids"], z["logits"])}; T = {}
    for s in P.STEMS:
        for i, v in cache.load_json(P.OUT / f"shares_{s}.json").items():
            p, t = X[f"{i}#{v['person']}"], v["draft"]; ws = t.split(); w = next(x for x in ws if x in ("man", "woman", "boy", "girl")); q = {x: float(p[at[x]]) for x in W.WORDS}; S = sum(q.values()); r = max((x for x in W.WORDS if x != w), key=q.get)
            if q[w] < W.LOW * S and q[r] >= W.HIGH * S and q[r] >= W.USE:
                T[f"{s}|{i}"] = ("person", t, W.say(t, w, r)); continue
            for kind, c, *_ in v["asked"]:
                j = ws.index(c) if c in ws else 0
                if kind == "colour" and ws.count(c) == 1 and "and" not in ws[max(j - 1, 0):j + 2]:
                    g = {x: float(p[at[x]]) for x in COLOURS if x in at}; S = sum(g.values()); r = max((x for x in g if x != c), key=g.get)
                    if c in g and g[c] < .2 * S and g[r] >= .5 * S:
                        ws[j] = r; ws[j - 1] = ("an" if r[0] in "aeiou" else "a") if ws[j - 1] in ("a", "an") else ws[j - 1]; T[f"{s}|{i}"] = ("colour", t, " ".join(ws)); break
    return T


if __name__ == "__main__":
    P.edits, P.TAG, P.TEXTS, P.TIMES, P.SLACK = edits, "fresh_person_eye", "eye_texts", 3, 0; dict(sheets=P.sheets, read=P.read)[sys.argv[1]]()
