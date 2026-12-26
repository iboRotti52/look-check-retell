"""Look's place inside the witness chain. (1) Is a rewrite made with a close look at Look's place true more often than one made at another place? The witness is the judge; pictures counted once. (2) The chain that takes Look's rewrite first and other own captions only if it is not believed.   CPU"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "", "scripts")]
import spelling  # noqa: E402
import witness_system as S  # noqa: E402
import one_repair as O  # noqa: E402
from lcr import cache, coco, data, metrics  # noqa: E402

coco.register(); Q, V, B, D, words = S.merged("doubt"), S.merged("write"), S.merged("believe"), S.load(S.OUT / "items.json"), spelling.lexicon()
R = {}


def pairs(sets):
    P = {}
    for s in sets:
        for i, t in D[s].items():
            k = f"{i}|{t}"
            if k in V and (e := V[k]["edits"])["re_look"] and e["re_else"] and e["re_look"] != e["re_else"]:
                P[i] = tuple(q != t and B.get(f"{i}|{q}", 1) < 0 for q in (e["re_look"], e["re_else"]))
    return P


for name, sets in dict(flickr=["validation", "validation-git"], coco=["cocodev0", "cocodev1"], all_drafts=["validation-git", "validation", "cocodev0", "cocodev1"]).items():
    P = np.array(list(pairs(sets).values())); a, b = int((P[:, 0] & ~P[:, 1]).sum()), int((~P[:, 0] & P[:, 1]).sum()); z = np.random.default_rng(415).binomial(a + b, .5, 200000); R[name] = dict(pictures=len(P), look_true=int(P[:, 0].sum()), else_true=int(P[:, 1].sum()), only_look=a, only_else=b, p=float(np.mean(np.abs(z - (a + b) / 2) >= abs(a - (a + b) / 2)))); print(name, R[name])


def first(s, edit):
    base, out = D[s], S.rows(s)["chain" if edit else "no_look"]
    for i, t in base.items():
        k = f"{i}|{t}"
        if k in V and edit and (q := V[k]["edits"][edit]) and q != t and B[f"{i}|{q}"] < 0 and not O.C.broken(q, t) and spelling.broken(q, words) is None and len(q.split()) >= O.SHORT:
            out[i] = q
    return out


if __name__ == "__main__":
    import exam as X
    C = {}
    for a, x in (("T", ""), ("S", "+lcr")):
        for s in ("cocodev0", "cocodev1"):
            r = S.rows(s + x)
            for n, c in {("B0" if a == "T" else "LCR"): r["draft"], a: r["chain"], f"{a}-first": first(s + x, "re_look"), f"{a}-first-else": first(s + x, "re_else")}.items():
                C.setdefault(n, {}).update(c)
    c = X.coco_scores(C); R["coco_scores"] = {n: {k: v[k] for k in ("U", "CHAIR_i", "CIDEr", "removed", "added", "LCR_U_minus_this")} for n, v in c.items()}; [print(n, v) for n, v in R["coco_scores"].items()]
    for s in ("validation", "validation-git"):
        ref = {i: data.references(i) for i in D[s]}; R[s] = {n: round(float(metrics.caption_scores(c, ref)["CIDEr"]), 4) for n, c in {"T": S.rows(s)["chain"], "T-first": first(s, "re_look"), "T-first-else": first(s, "re_else"), "S": S.rows(s + "+lcr")["chain"], "S-first": first(s + "+lcr", "re_look"), "S-first-else": first(s + "+lcr", "re_else")}.items()}; print(s, R[s])
    cache.save_json(R, HERE / "look_first.json")
