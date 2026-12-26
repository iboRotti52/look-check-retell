"""Which words does the captioner use more or less often than people, and which human word does it replace by which? CPU, stored data.

    python explore/roots/altyazici/habits.py            # -> habits.json (cocofit: beam, n1, n2)
rate = captions per 1,000 with the word. people: mean over the five captions. flickr: the 15,000 training captions (half A).
Confusion h -> w: the draft says w, no person does; at least 3 of 5 people say h, the draft does not.
"""
import collections
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/learned"), str(ROOT)]
import eye_law as L  # noqa: E402
from lcr import cache, coco, data  # noqa: E402

STOP = set("a an the of in on at with to and is are his her its their while by from for up down next front that it s there this as some be being has have".split())


def lemma(w, memo={}):
    from nltk.corpus import wordnet as wn
    if w not in memo:
        v = wn.morphy(w, wn.VERB); n = wn.morphy(w, wn.NOUN); memo[w] = v if v and w.endswith(("ing", "ed")) else n if n and w.endswith("s") else w
    return memo[w]


toks = lambda t: re.findall(r"[a-z]+", t.lower().replace("t-shirt", "tshirt").replace("t - shirt", "tshirt"))
bag = lambda t: {lemma(w) for w in toks(t)} - STOP


def phrases(t):
    w = toks(t); return {" ".join(w[k:k + 3]) for k in range(len(w) - 2)}


def rates(caps, f):
    c = collections.Counter(x for t in caps for x in f(t)); return {k: 1000 * v / len(caps) for k, v in c.items()}


def main():
    coco.register(); R = {}; ids = [f"cocofit{k}_{n:04d}" for k in range(3) for n in range(1000)]; H = {i: coco.row(i)["captions"] for i in ids}; people = [c for i in ids for c in H[i]]; A = [c for i in data.ids("A") for c in data.references(i)]
    src = {s: {r["id"]: r["draft"] for k in range(3) for r in cache.load_json(L.P / f"A_cocofit{k}{L.TAIL[s]}_lcr4.json")} for s in ("beam", "n1", "n2")}
    for name, f, least in (("word", bag, 5), ("phrase", phrases, 4)):
        hum, fl = rates(people, f), rates(A, f)
        for s, D in src.items():
            cap = rates(list(D.values()), f); key = lambda w: np.log((cap.get(w, 0) + 1) / (hum.get(w, 0) + 1)); W = [w for w in set(cap) | set(hum) if max(cap.get(w, 0), hum.get(w, 0)) >= least]
            gap = sorted(W, key=lambda w: hum.get(w, 0) - cap.get(w, 0)); row = lambda w: [w, round(cap.get(w, 0), 1), round(hum.get(w, 0), 1), round(fl.get(w, 0), 1)]
            fx, fy = np.array([np.log((fl.get(w, 0) + 1) / (hum.get(w, 0) + 1)) for w in W]), np.array([key(w) for w in W]); r = lambda x: np.argsort(np.argsort(x)); R[f"{s} {name}"] = dict(over=[row(w) for w in gap[:45]], under=[row(w) for w in gap[::-1][:45]], spearman_with_flickr=float(np.corrcoef(r(fx), r(fy))[0, 1]), n=len(W))
    conf, where, fl = collections.Counter(), {}, rates(A, bag); base_w, base_h = collections.Counter(), collections.Counter()
    for i in ids:
        b = bag(src["beam"][i]); n = collections.Counter(w for c in H[i] for w in bag(c)); extra, lost = [w for w in b if not n[w]], [h for h, k in n.items() if k >= 3 and h not in b]; base_w.update(extra); base_h.update(lost)
        for w in extra:
            for h in lost:
                conf[h, w] += 1; where.setdefault((h, w), []).append(i)
    N = len(ids); R["confusions"] = [dict(people=h, captioner=w, n=n, expected=round(base_h[h] * base_w[w] / N, 1), flickr=[round(fl.get(h, 0), 1), round(fl.get(w, 0), 1)], ids=where[h, w][:12]) for (h, w), n in conf.most_common() if n >= 4 and n >= 3 * base_h[h] * base_w[w] / N][:90]
    R["unsupported words"] = base_w.most_common(80); R["missed words"] = base_h.most_common(80); R["length"] = {k: float(np.mean([len(toks(t)) for t in v])) for k, v in dict(people=people, flickr=A, **{s: D.values() for s, D in src.items()}).items()}
    cache.save_json(R, HERE / "habits.json")
    for k in ("beam word", "beam phrase", "n1 word"):
        print("\n==", k, "spearman", round(R[k]["spearman_with_flickr"], 2), R[k]["n"]); print("over [captioner people flickr]:", "; ".join(f"{w} {a}/{b}/{c}" for w, a, b, c in R[k]["over"])); print("under:", "; ".join(f"{w} {a}/{b}/{c}" for w, a, b, c in R[k]["under"]))
    print("\n== confusions"); print("; ".join(f"{c['people']}->{c['captioner']} {c['n']} ({c['expected']}) f{c['flickr']}" for c in R["confusions"])); print("\nunsupported", R["unsupported words"]); print("\nmissed", R["missed words"]); print(R["length"])


if __name__ == "__main__":
    main()
