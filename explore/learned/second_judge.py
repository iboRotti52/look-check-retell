"""A second blind judge from another model family on 100 images of the three final judgings (protocol, "İkinci, farklı aileden hakem"). CPU.

    python explore/learned/second_judge.py make      # -> output/judge/final_second (new random letters)
    python explore/learned/second_judge.py read      # after labels.json -> second_judge.json
"""
import sys

import numpy as np

import final_read as F
import judge_distinct as J
import named
from lcr import cache, config

OUT = config.ROOT / "output/judge/final_second"; NAMES = ("beam", "git", "flickr")


def first():
    return {f"{n}|{k['key']}": (L, k) for n in NAMES for _, L, k in F.rows(n)}


def make():
    A = first(); q = sorted(A); q = [q[i] for i in sorted(np.random.default_rng(2026).permutation(len(q))[:100])]; T = {k: {a: A[k][1][a] for a in ("B0", "rerank", "LCR")} for k in q}; p = config.ROOT / "explore/combined/out/final_texts_second.json"; cache.save_json(T, p); named.fetch = lambda ids: None; J.make("final_second", str(p), "B0", "rerank", "LCR")


def read():
    A, R = first(), F.rows("second"); one = [(i, A[k["key"]][0], k) for i, _, k in R]; O = dict(second=F.read(R), first_on_the_same=F.read(one)); s = lambda L, a, b: np.sign(L[a]["score"] - L[b]["score"]); p = np.array([(s(x[1], "LCR", "B0"), s(y[1], "LCR", "B0")) for x, y in zip(R, one) if x[2]["LCR"] != x[2]["B0"]]); both = (p != 0).all(1); lab = np.array([(x[1][a][f], y[1][a][f]) for f in ("absent",) for x, y in zip(R, one) for a in {x[2]["letters"][a]: a for a in F.rows and ("B0", "rerank", "LCR")}.values()])
    po = float((lab[:, 0] == lab[:, 1]).mean()); pe = float(lab[:, 0].mean() * lab[:, 1].mean() + (1 - lab[:, 0].mean()) * (1 - lab[:, 1].mean())); O["agreement"] = dict(pairs=len(p), both_decided=int(both.sum()), same_direction=int((p[both][:, 0] == p[both][:, 1]).sum()), absent_labels=len(lab), absent_same=round(po, 3), absent_kappa=round((po - pe) / (1 - pe), 3)); [print(k, v) for k, v in O.items()]; cache.save_json(O, config.ROOT / "explore/learned/second_judge.json")


if __name__ == "__main__":
    dict(make=make, read=read)[sys.argv[1]]()
