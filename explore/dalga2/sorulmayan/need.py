"""How good must a doubt be? What a rewrite does to a caption that was right and to one that was wrong, from stored blind verdicts. CPU, no new label."""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; J = HERE.parents[2] / "output/judge"; L = lambda f: json.load(open(f)); rng = np.random.default_rng(415); OUT = {}


def pairs(tag, a, b, f=lambda k: True):
    """[(draft score, new score)] of the images where the two captions differ"""
    K, Y = L(J / tag / "key.json")["items"], L(J / tag / "labels.json"); return [(Y[str(n + 1)][k["letters"][a]]["score"], Y[str(n + 1)][k["letters"][b]]["score"], k["id"]) for n, k in enumerate(K) if a in k["letters"] and b in k["letters"] and k[a] != k[b] and f(k)]


def read(name, P, bad=3):
    x, y = np.array([p[0] for p in P]), np.array([p[1] for p in P]); w = x <= bad; g = lambda m: dict(n=int(m.sum()), better=round(float((y > x)[m].mean()), 2), worse=round(float((y < x)[m].mean()), 2), clean_after=round(float((y > bad)[m].mean()), 2), mean=round(float((y - x)[m].mean()), 2))
    R = dict(right=g(~w), wrong=g(w)); r, c = R["wrong"], R["right"]
    need = lambda a, b: round(float(b / (a + b)), 2) if a + b > 0 and b > 0 else 0.
    R["precision so that"] = {"score gains": need(r["mean"], -c["mean"]), "as many better as worse": need(r["better"] - r["worse"], c["worse"] - c["better"]), "better is twice worse": need(r["better"] - 2 * r["worse"], 2 * c["worse"] - c["better"]), "fewer faulty captions": need(r["clean_after"], 1 - c["clean_after"])}
    OUT[name] = R; print(name); [print("   ", k, v) for k, v in R.items()]


if __name__ == "__main__":
    K = L(J / "supheci_rand/key.json"); print(K["arms"], {k: str(v)[:60] for k, v in K["items"][0].items()})
    from collections import Counter
    print(Counter(k["source"] for k in K["items"]))
    for s in sorted({k["source"] for k in K["items"]}): read("supheci_rand " + s, pairs("supheci_rand", K["arms"][0], K["arms"][-1], lambda k: k["source"] == s))
    for t in ("ilk_ilkeler_say", "ilk_ilkeler_dev"): read(t, pairs(t, "LCR", "say"))
    read("both 'say' rounds", pairs("ilk_ilkeler_say", "LCR", "say") + pairs("ilk_ilkeler_dev", "LCR", "say"))
    json.dump(OUT, open(HERE / "need.json", "w"), indent=1)
