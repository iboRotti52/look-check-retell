"""Counted picture of the nouns of our drafts on Flickr8k (NOT.md). CPU -> out/counts.json

    python explore/flickr/check/count_things.py
"""
import collections
import sys

import numpy as np

import nouns as N
from lcr import cache, chair, coco, config, data

FILES = {"B": config.CACHE / "pipeline/A_B_lcr4.json", "validation": config.ROOT / "output/reh_exam/data/cache/pipeline/A_validation_lcr4.json", "validation-git": config.ROOT / "output/reh_exam/data/cache/pipeline/A_validation-git_lcr4.json"}


def claims_of(split):
    """[(image, thing, answer, share, word, draft)]"""
    return [(r["id"], n, *N.answer(n, tuple(data.references(r["id"]))), w, r["draft"]) for r in sorted(cache.load_json(FILES[split]), key=lambda r: r["id"]) for n, (_, w) in N.claims(r["draft"]).items()]


def chao(captions):
    """{thing: (images that say it, images where it is there and nobody said it, at least)}: Chao's lower bound from how many of five people say it."""
    out = {}
    for n in N.NAMES:
        f = collections.Counter(sum(bool(N.bag(t) & N.KNOWN[n]["own"]) for t in c) for c in captions); said = sum(v for k, v in f.items() if k); out[n] = (said, .8 * f[1] ** 2 / (2 * max(f[2], 1)))
    return out


if __name__ == "__main__":
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); R = {}
    for s in FILES:
        C = claims_of(s); kinds = collections.Counter(c[2] for c in C); inside = lambda c: bool(set(metric.mentions(c[4])) - {"orange"}); R[s] = dict(images=len(cache.load_json(FILES[s])), claims=len(C), answers=dict(kinds), unsaid_in_COCO_80=sum(inside(c) for c in C if c[2] != "said"), unsaid=sum(c[2] != "said" for c in C), rival_in_COCO_80=sum(inside(c) for c in C if c[2] == "rival")); print(s, R[s])
        per = {n: collections.Counter(c[2] for c in C if c[1] == n) for n in N.NAMES}; R[s]["per_thing"] = {n: dict(v) for n, v in per.items() if v}
        print("  most unsaid:", sorted(((sum(v.values()) - v["said"], n, dict(v)) for n, v in per.items()), key=lambda x: -x[0])[:30])
        r = np.random.default_rng(415); q = [c for c in C if c[2] == "rival"]
        if s == "B":
            for k in r.permutation(len(q))[:25]:
                print("   rival", q[k][1], round(q[k][3], 1), "|", q[k][5], "|", data.references(q[k][0])[:3])
            q = [c for c in C if c[2] == "silent"]
            for k in r.permutation(len(q))[:15]:
                print("   silent", q[k][1], "|", q[k][5], "|", data.references(q[k][0])[:3])
    T = [tuple(data.references(i)) for h in "AB" for i in data.ids(h)]; K = chao(T); R["things"] = {n: dict(said=a, said_by_two=sum(sum(bool(N.bag(t) & N.KNOWN[n]["own"]) for t in c) >= 2 for c in T), unsaid_at_least=round(b), spoken=round(a / (a + b), 2), rival=sum(N.answer(n, c)[0] == "rival" for c in T)) for n, (a, b) in K.items()}
    print({n: (v["said"], v["said_by_two"], v["spoken"], v["rival"]) for n, v in R["things"].items()}); cache.save_json(R, N.HERE / "out/counts.json")
