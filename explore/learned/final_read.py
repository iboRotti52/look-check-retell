"""Reads the blind judge of the whole system (protocol, "Son sistemin kör hakemi"). CPU.

    python explore/learned/final_read.py NAME [NAME ...]      # labels of output/judge/final_NAME -> final_read_NAME.json (several names are pooled as well)
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
from lcr import cache, config  # noqa: E402

PAIRS = (("LCR", "B0"), ("rerank", "B0"), ("LCR", "rerank"))


def rows(name):
    """[(image, {arm: label}, {arm: caption})]"""
    out = config.ROOT / f"output/judge/final_{name}"; Q, J = cache.load_json(out / "key.json")["items"], cache.load_json(out / "labels.json")
    for n, k in enumerate(Q):
        assert set(J[str(n + 1)]) == set(k["printed"]), (name, n + 1)
    return [(k["id"], {a: J[str(n + 1)][k["letters"][a]] for a in k["letters"]}, k) for n, k in enumerate(Q)]


def read(R, pairs=None):
    ids = np.array([i for i, *_ in R]); u, g = np.unique(ids, return_inverse=True); W = np.random.default_rng(415).multinomial(len(u), np.full(len(u), 1 / len(u)), 5000)[:, g]; out = {}
    for a, b in pairs or PAIRS:
        m = np.array([k[a] != k[b] for *_, k in R]); d = np.array([L[a]["score"] - L[b]["score"] for _, L, _ in R]); w = W * m; s = lambda x: [round(float(x[m].mean()), 3), *np.quantile((w @ x) / np.maximum(w.sum(1), 1), [.025, .975]).round(3).tolist()]; at = lambda f, x: int(sum(L[x][f] for (_, L, _), t in zip(R, m) if t))
        out[f"{a} vs {b}"] = dict(different=int(m.sum()), better=int((d[m] > 0).sum()), worse=int((d[m] < 0).sum()), tie=int((d[m] == 0).sum()), score=s(d), absent=[at("absent", b), at("absent", a)], broken=[at("broken", b), at("broken", a)])
    return out


if __name__ == "__main__":
    N = sys.argv[1:]; A = {n: rows(n) for n in N}; O = {n: read(r) for n, r in A.items()}
    if len(N) > 1:
        O["together"] = read([x for r in A.values() for x in r])
    [print(n, k, v) for n, o in O.items() for k, v in o.items()]; cache.save_json(O, config.ROOT / f"explore/learned/final_read_{'_'.join(N)}.json")
