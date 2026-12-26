"""Flickr8k-only row: is it better to write only the better person word (as person_word.py) than to tell the caption again? Flickr8k validation, ours and GIT.   python own_person.py -> output/judge/final_own_person"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/flickr/check", "explore/combined", "")]
import judge_distinct as J  # noqa: E402
import named  # noqa: E402
import person_word as W  # noqa: E402
from lcr import cache, config  # noqa: E402

named.fetch = lambda ids: None; z = np.load(config.CACHE / "learned/curve/fliceye_v2/tag_validation.npz"); at = {w: list(map(str, z["names"])).index(f"?{w}") for w in W.WORDS}; P = {str(i): {w: 1 / (1 + math.exp(-float(v[k]))) for w, k in at.items()} for i, v in zip(z["ids"], z["logits"])}; T, n, O = {}, W.C.words, ROOT / "explore/combined/out"


def doubt(i, text):
    """The question of the Flickr8k eye itself: of the people who write this word or a rival, how many write this one?"""
    ws = n(text).split(); here = [w for w in ws if w in W.FORMS]
    if len(here) != 1 or W.OTHERS & set(ws):
        return None
    p = P[i]; own = W.FORMS[here[0]]; r = max((w for w in W.WORDS if w != own), key=p.get); return (here[0], r) if p[own] < W.LOW and p[r] >= W.HIGH else None


for s in ("validation", "validation-git"):
    raw = {r["id"]: r["draft"] for r in cache.load_json(config.CACHE / f"pipeline/A_{s}_lcr4.json")}; things, people = (cache.load_json(O / f"own_{k}/sys_{s}.json") for k in ("things", "people")); left = set(things["doubted"]) | set(things["spelt"]); q = {i: d for i, t in raw.items() if i not in left and (d := doubt(i, t))}
    again = {i: n(v["text"]["system"]) for i, v in people["doubted"].items() if i not in left}; k = set(q) | set(again); T |= {f"{s}|{i}": dict(B0=n(raw[i]), again=again.get(i, n(raw[i])), LCR=W.say(raw[i], *q[i]) if i in q else n(raw[i])) for i in k}; print(s, "word only", len(q), "| told again", len(again), "| both", len(set(q) & set(again)))
T = {k: t for k, t in T.items() if len(set(t.values())) > 1}; p = HERE / "own_person_texts.json"; cache.save_json(T, p); J.make("final_own_person", str(p), "B0", "again", "LCR")
