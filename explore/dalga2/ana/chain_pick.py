"""Which believed caption should the chain take? Four ways without a tuned number, automatic scores only (development).   CPU"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "", "scripts")]
import one_repair as O  # noqa: E402
import witness_system as S  # noqa: E402
from lcr import cache, coco, data, metrics  # noqa: E402

coco.register(); D, Q, V, B = S.load(S.OUT / "items.json"), S.merged("doubt"), S.merged("write"), S.merged("believe"); idf = cache.load_json(ROOT / "explore/learned/say_idf.json"); top = max(idf.values()) if isinstance(idf, dict) else 1.
content = lambda t: set(O.C.words(t).split()) - {"a", "an", "the", "is", "are", "of", "and", "in", "on", "at", "to", "with", "his", "her", "its", "their", "s"}


def f1(a, b):
    a, b = content(a), content(b); return 2 * len(a & b) / max(len(a) + len(b), 1)


PICKS = {"T": lambda i, t: (lambda q, lp: lp), "T:near": lambda i, t: (lambda q, lp: (f1(q, t), lp)), "T:near+lp": lambda i, t: (lambda q, lp: math.log(f1(q, t) + .05) + lp), "T:sure": lambda i, t: (lambda q, lp: -B[f"{i}|{q}"])}


def rows(s, name):
    base = D[s]; return S.rows(s, pick=lambda i: PICKS[name](i, base[i]))["chain"]


if __name__ == "__main__":
    import exam as X
    C = {"B0": {}, "LCR": {}}
    for s in ("cocodev0", "cocodev1"):
        C["B0"].update(D[s]); C["LCR"].update(D[s + "+lcr"])
        for n in PICKS:
            C.setdefault(n, {}).update(rows(s, n))
    c = X.coco_scores(C); R = {n: {k: v[k] for k in ("U", "CHAIR_i", "recall", "CIDEr", "removed", "added")} for n, v in c.items()}; [print(n, v) for n, v in R.items()]
    for s in ("validation", "validation-git"):
        ref = {i: data.references(i) for i in D[s]}; R[s] = {n: round(float(metrics.caption_scores(rows(s, n), ref)["CIDEr"]), 4) for n in PICKS}; print(s, R[s])
    G = {n: rows("validation", n) for n in ("T", "T:near", "T:near+lp")}; e = [(D["validation"][i], *(G[n][i] for n in G)) for i in list(D["validation"])[:260]]; [print("  D", a, "\n    T", b, "\n    near", c_, "\n    near+lp", d) for a, b, c_, d in [q for q in e if len(set(q[1:])) > 1][:12]]
    cache.save_json(R, HERE / "chain_pick.json")
