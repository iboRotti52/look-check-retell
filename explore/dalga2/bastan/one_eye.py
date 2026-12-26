"""Q1: the word eye (taught by human captions only) as the object Check. CPU.  python one_eye.py"""
import sys, math, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/genel/ilk_ilkeler")]
from pool import *
HERE = Path(__file__).resolve().parent      # pool.py has a HERE of its own
import eye_curve as EC
from sklearn.metrics import roc_auc_score as auc
SPL = ["cocofit0", "cocofit1", "cocofit2", "cocodev0", "cocodev1"]
def plurals(w): return {w, w + "s", w + "es", w[:-1] + "ies" if w.endswith("y") else w, {"person": "people", "man": "men", "woman": "women", "child": "children", "knife": "knives", "mouse": "mice", "sheep": "sheep"}.get(w, w)}
def names_of(at):
    """object -> list of word sets; a name of several words counts by its rarest word"""
    out = {}
    for syn, node in metric.node.items():
        ws = syn.split(); k = [[at[p] for p in plurals(w) if p in at] for w in ws]
        if all(k): out.setdefault(node, []).append(k)
    return out
class One:
    def __init__(self, split):
        z = np.load(L / f"rival/tag_{split}.npz"); self.at = {str(n): k for k, n in enumerate(z["names"])}; self.x = {str(i): 1 / (1 + np.exp(-v.astype(float))) for i, v in zip(z["ids"], z["logits"])}; self.names = names_of({n: k for n, k in self.at.items() if n[0] != "?"})
    def share(self, i, o):
        """largest predicted share of people who use a name of o"""
        p = self.x[i]; f = lambda ks: min(1 - np.prod([1 - p[j] for j in k]) for k in ks); return max((float(f(k)) for k in self.names.get(o, [])), default=1e-4)
lg = lambda p: math.log(max(min(p, 1 - 1e-6), 1e-6) / (1 - max(min(p, 1 - 1e-6), 1e-6)))
def claims_():
    rows = []
    for s in SPL:
        E = One(s); z = np.load(L / f"tag_{s}.npz"); nm = list(map(str, z["names"])); O = {str(i): v for i, v in zip(z["ids"], z["logits"])}
        for src in ("", "-git") if "dev" in s else ("",):
            for r in cache.load_json(P / f"A_{s}{src}_lcr4.json"):
                m = coco.row(r["id"]); t = metric.ground_truth(m["objects"], m["captions"])
                rows += [dict(i=r["id"], g=s[:7] + src, o=o, wrong=o not in t, one=lg(E.share(r["id"], o)), two=float(O[r["id"]][nm.index(o)])) for o in sorted(set(metric.mentions(r["draft"])) - {"orange"})]
    return rows
def fitted(rows):
    f = [r for r in rows if r["g"] == "cocofit"]; x, y = np.array([r["one"] for r in f]), np.array([not r["wrong"] for r in f], float); t = EC.logistic(x, y); return t
if __name__ == "__main__":
    q = claims_(); t = fitted(q); e = One("cocodev0"); print("objects without a name in the vocabulary:", sorted(set(metric.node.values()) - set(e.names))); print("belief", t); out = {}
    for g in ("cocofit", "cocodev", "cocodev-git"):
        r = [x for x in q if x["g"] == g]; y = np.array([x["wrong"] for x in r]); a, b = np.array([x["one"] for x in r]), np.array([x["two"] for x in r]); P1 = 1 / (1 + np.exp(-(t[0] * a + t[1]))); P2 = np.array([B(x["two"]) for x in r]); both = [P1, P2]
        out[g] = dict(claims=len(r), wrong=int(y.sum()), auroc_word_eye=round(auc(y, -a), 4), auroc_object_eye=round(auc(y, -b), 4), doubted_word=[int((P1 < .5).sum()), int(y[P1 < .5].sum())], doubted_object=[int((P2 < .5).sum()), int(y[P2 < .5].sum())]); print(g, out[g])
        for x, p in sorted(zip(r, P1), key=lambda v: v[1]) if g == "cocodev" else ():
            if p < .5 and not x["wrong"]: print("   doubted but true", x["o"], round(p, 2), "object eye", round(B(x["two"]), 2))
        if g == "cocodev": print("   missed by the word eye, seen by the object eye", [(x["o"], round(p, 2)) for x, p, p2 in zip(r, P1, P2) if x["wrong"] and p >= .5 and p2 < .5])
    cache.save_json(dict(belief=list(map(float, t)), **out), HERE / "one_eye.json")
