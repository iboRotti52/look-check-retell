"""Blind fault count of the rows of the proposal on Flickr8k validation, after run_rows.sh. CPU.

    python explore/flickr/olcum/rows_judge.py make      # -> output/judge/flickr_olcum_rows; then: bash explore/learned/astra_judge.sh flickr_olcum_rows 5 explore/learned/FAULTS.md
    python explore/flickr/olcum/rows_judge.py read      # -> out/rows_judge.json
Images: every caption that B1 changes (18; OWLv2 contradicts, the noun is replaced) + the start of the random order of sample.py, 200 in all. B0+ and CEM+ rewrite most captions, so the random images are the fair reading for them; B1 and LCR change few, so their changed captions are counted completely (LCR: out/faults.json).
"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/learned"), str(ROOT / "explore/combined"), str(ROOT)]
from lcr import cache, claims, config, guided  # noqa: E402

KINDS, ARMS, P, TAG = ("object", "action", "count", "attribute", "broken"), ("B0", "B1", "B0+", "CEM+", "LCR"), config.CACHE / "pipeline", "flickr_olcum_rows"


def texts():
    T = cache.load_json(HERE / "out/texts.json"); n = lambda t: " ".join(claims.words(" ".join(claims.words(t)))); row = lambda f: cache.load_json(P / f"retell_eval_validation_{f}.json")["captions"]; b1 = {r["id"]: guided.b1(r) for r in cache.load_json(P / "A_validation_lcr4.json")}
    b0p, cem = row("b0plus_s4c_lcr4"), row("ours_cemplus_lcr4"); return {i: {"B0": n(T[i]["B0"]), "B1": n(b1[i]), "B0+": n(b0p[i]), "CEM+": n(cem[i]), "LCR": n(T[i]["LCR"])} for i in T}


def make():
    import judge_distinct as J
    import named
    named.fetch = lambda ids: None; T = texts(); ids = sorted(T); order = [ids[k] for k in np.random.default_rng(2026).permutation(len(ids))]; b1 = [i for i in ids if T[i]["B1"] != T[i]["B0"]]; n = max(k for k in range(201) if len({*order[:k], *b1}) <= 200); take = sorted({*order[:n], *b1})
    cache.save_json(dict(random=order[:n], b1=b1), HERE / "out/rows_sample.json"); cache.save_json({i: T[i] for i in take}, HERE / "out/rows_judge_texts.json"); print(n, "random,", len(b1), "changed by B1; changed in the random images:", {a: sum(T[i][a] != T[i]["B0"] for i in order[:n]) for a in ARMS[1:]})
    J.make("all_flickr_tmp", str(HERE / "out/rows_judge_texts.json"), *ARMS); os.rename(config.ROOT / "output/judge/all_flickr_tmp", config.ROOT / "output/judge" / TAG)


def read():
    D, S = config.ROOT / "output/judge" / TAG, cache.load_json(HERE / "out/rows_sample.json"); K, L = cache.load_json(D / "key.json")["items"], cache.load_json(D / "labels.json"); out = {}
    R = {k["id"]: {a: (lambda x: [int(any(x[f] for f in KINDS)), *(x[f] for f in KINDS)])(L[str(n + 1)][k["letters"][a]]) for a in ARMS} for n, k in enumerate(K)}
    for name, ids, arms in (("random", S["random"], ARMS), ("changed by B1", S["b1"], ("B0", "B1"))):
        x = {a: np.array([R[i][a] for i in ids]) for a in arms}; g = np.random.default_rng(415).integers(0, len(ids), (5000, len(ids))); band = lambda v: [round(100 * float(v.mean()), 1), *np.quantile(100 * v[g].mean(1), [.025, .975]).round(1).tolist()]
        out[name] = dict(images=len(ids), **{a: {f: dict(captions=int(x[a][:, j].sum()), percent=band(x[a][:, j]), minus_draft=band(x[a][:, j] - x["B0"][:, j]), repaired=int(((x["B0"][:, j] == 1) & (x[a][:, j] == 0)).sum()), spoiled=int(((x["B0"][:, j] == 0) & (x[a][:, j] == 1)).sum())) for j, f in enumerate(("any", *KINDS))} for a in arms})
    cache.save_json(out, HERE / "out/rows_judge.json"); [print(s, a, f, q) for s, v in out.items() for a, r in v.items() if isinstance(r, dict) for f, q in r.items()]


if __name__ == "__main__":
    dict(make=make, read=read)[sys.argv[1]]()
