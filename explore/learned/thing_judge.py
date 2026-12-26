"""Blind judge of the thing repairs (protocol, "Üçüncü göz"): thing_judge.py for thing_system.py. CPU.

    python explore/learned/thing_judge.py make fit | dev      # -> output/judge/thing_<split>; judge; judge_distinct.py score verb_<split>
    python explore/learned/thing_judge.py decide fit                # the registered gates per arm on beam -> thing_judge_<split>.json
A repair that did not pass Check is the draft itself.
"""
import sys

import numpy as np

import eye_system as Y
import judge_distinct as J
from lcr import cache, config

# ARM: the arm that passed on cocofit, the only one in the dev exam
ARMS = ("draft", "cut", "go", "own"); STEMS = dict(fit=["cocofit0", "cocofit1", "cocofit2"], dev=["cocodev0", "cocodev1"]); ARM, NOISY = "cut", dict(fit=["cocofit0-n1", "cocofit0-n2"], dev=["cocodev0-git", "cocodev1-git"])


def read(stems, tail):
    return {f"{tail}|{i}" if "-" not in s else f"{s.split('-')[1]}|{i}": {a: v[a] or v["draft"] for a in ARMS} for s in stems for i, v in cache.load_json(Y.OUT / f"thing_{s}.json").items()}


def make(split):
    if split == "dev":                                                     # the one exam: the arm that passed, every changed caption
        T = {k: {a: v[a] for a in ("draft", ARM)} for k, v in (read(STEMS[split], "beam") | read(NOISY[split], "")).items() if v[ARM] != v["draft"]}; cache.save_json(T, Y.OUT / "thing_texts_dev.json"); return J.make("thing_dev", str(Y.OUT / "thing_texts_dev.json"), "draft", ARM)
    T = read(STEMS[split], "beam"); N = read(NOISY[split], ""); k = sorted(N); k = [k[i] for i in sorted(np.random.default_rng(415).permutation(len(k))[:40])]; print(len(T), "beam", len(N), "others, judged", len(k)); T |= {i: N[i] for i in k}; T = {i: v for i, v in T.items() if len(set(v.values())) > 1}; cache.save_json(T, Y.OUT / f"thing_texts_{split}.json")
    J.make(f"thing_{split}", str(Y.OUT / f"thing_texts_{split}.json"), *ARMS)


def decide(split):
    out = config.ROOT / f"output/judge/thing_{split}"; Q, L = cache.load_json(out / "key.json")["items"], cache.load_json(out / "labels.json"); R = {}
    for g, f in (("beam", lambda k: k.startswith("beam|")), ("others", lambda k: not k.startswith("beam|")), ("all", lambda k: True)):
        for a in (ARMS[1:] if split == "fit" else (ARM,)):
            q = [(L[str(n + 1)][k["letters"][a]], L[str(n + 1)][k["letters"]["draft"]]) for n, k in enumerate(Q) if f(k["key"]) and k[a] != k["draft"]]; d = np.array([x["score"] - y["score"] for x, y in q]); better, worse = int((d > 0).sum()), int((d < 0).sum()); ci = np.quantile(d[np.random.default_rng(415).integers(0, len(d), (5000, len(d)))].mean(1), [.025, .975]).round(3).tolist(); absent = [sum(y["absent"] for _, y in q), sum(x["absent"] for x, _ in q)]
            R[f"{g}|{a}"] = dict(n=len(q), better=better, worse=worse, tie=len(q) - better - worse, mean=round(float(d.mean()), 3), ci95=ci, absent=absent, broken=[sum(y["broken"] for _, y in q), sum(x["broken"] for x, _ in q)], passes=bool(better >= 2 * worse and ci[0] > 0 and absent[1] <= absent[0])); print(g, a, R[f"{g}|{a}"])
    cache.save_json(R, config.ROOT / f"explore/learned/thing_judge_{split}.json")


if __name__ == "__main__":
    dict(make=make, decide=decide)[sys.argv[1]](sys.argv[2])
