"""Reads a blind judge of three or more arms by source, only labels and key. CPU.

    read_judge.py make TAG texts.json arm1 arm2 ...      # the sheets; COCO pictures are fetched, Flickr8k's are here
    read_judge.py TAG new old [out.json]                 # after astra_judge.sh TAG
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT)]
from lcr import cache  # noqa: E402


def compare(K, J, a, b):
    """a - b over the images in which the two captions differ; intervals over images."""
    L = [(k["id"], *(J[str(n + 1)][k["letters"][x]] for x in (a, b))) for n, k in enumerate(K) if k and k[a] != k[b]]
    if not L:
        return dict(n=0)
    d = np.array([x["score"] - y["score"] for _, x, y in L], float); _, g = np.unique([i for i, *_ in L], return_inverse=True); w = np.random.default_rng(415).multinomial(g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), 5000)[:, g]
    return dict(n=len(L), better=int((d > 0).sum()), worse=int((d < 0).sum()), tie=int((d == 0).sum()), score=[round(float(d.mean()), 3), *np.quantile(w @ d / np.maximum(w.sum(1), 1), [.025, .975]).round(3).tolist()], absent={b: sum(y["absent"] for *_, y in L), a: sum(x["absent"] for _, x, _ in L)}, broken={b: sum(y["broken"] for *_, y in L), a: sum(x["broken"] for _, x, _ in L)})


def make(tag, path, *arms):
    sys.path[:0] = [str(ROOT / "explore/learned"), str(ROOT / "explore/combined")]
    import judge_distinct as J
    import named
    get = named.fetch; named.fetch = lambda ids: get([i for i in ids if i.startswith("coco")]); J.make(tag, path, *arms)


if __name__ == "__main__":
    if sys.argv[1] == "make":
        sys.exit(make(*sys.argv[2:]))
    tag, a, b = sys.argv[1:4]; O = ROOT / "output/judge" / tag; K, J = cache.load_json(O / "key.json")["items"], cache.load_json(O / "labels.json"); R = {}
    for s in ("all", *sorted({k["source"] for k in K})):
        Q = [k if s in ("all", k["source"]) else None for k in K]; R[s] = {f"{x} - {y}": compare(Q, J, x, y) for x, y in ((a, b), (a, "B0"), (b, "B0"))}; [print(s, k, v) for k, v in R[s].items()]
    cache.save_json(R, Path(sys.argv[4]) if len(sys.argv) > 4 else Path(__file__).parent / f"judge_{tag}.json")
