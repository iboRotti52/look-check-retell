"""Stored captions of every image and what the stored eyes think of them. CPU. Imported by the other scripts here."""
import math, pickle, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "explore/roots/eylem_sayi"), str(ROOT / "explore/learned")]
import wordeye as M, words as W, lcr_rows as R, spelling
from lcr import cache, chair, coco, config
coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); L = config.CACHE / "learned"; P = config.CACHE / "pipeline"; B = R.Y.E.belief()
norm = R.Y.C.words
def load(split):
    """{image: {source: caption}}, images in order"""
    out = {}
    d = lambda s: {r["id"]: norm(r["draft"]) for r in cache.load_json(P / f"A_{s}_lcr4.json")}
    src = dict(beam=d(split)); cons = cache.load_json(P / f"A_{split}_lcr4_cons.json"); src["s1"] = {i: norm(v["examples"][0]) for i, v in cons.items()}; src["s2"] = {i: norm(v["examples"][1]) for i, v in cons.items() if len(v["examples"]) > 1}
    for t in ("n1", "n2", "git", "vitgpt2", "blipl", "blip2"):
        if (P / f"A_{split}-{t}_lcr4.json").exists(): src[t] = d(f"{split}-{t}")
    if (R.Y.OUT / f"sys_{split}.json").exists() and (R.Y.OUT / f"verb_{split}.json").exists(): src["lcr"] = {i: norm(t) for i, t in R.rows(split)["system"].items()}
    return {i: {s: src[s][i] for s in src if i in src[s] and src[s][i]} for i in sorted(src["beam"])}
class Eyes:
    def __init__(self, split):
        f = lambda n: np.load(L / f"{n}tag_{split}.npz"); z = f("rival/"); self.w = {str(i): 1 / (1 + np.exp(-x.astype(float))) for i, x in zip(z["ids"], z["logits"])}; self.at = {str(n): k for k, n in enumerate(z["names"])}
        z = f(""); self.o = {str(i): dict(zip(map(str, z["names"]), map(float, x))) for i, x in zip(z["ids"], z["logits"])}
        z = f("thing/"); self.t = {str(i): x for i, x in zip(z["ids"], z["logits"])}; self.tn = {str(n): k for k, n in enumerate(z["names"])}
    def use(self, i, t):
        """predicted share of people for every content word (None: not in the vocabulary)"""
        return [(w, float(self.w[i][self.at[w]]) if w in self.at else None) for w in dict.fromkeys(re.findall(r"[a-z]+", t)) if w not in M.FUNCTION]
    def objects(self, i, t): return {o: B(self.o[i][o]) for o in set(metric.mentions(t)) - {"orange"}}
    def verbs(self, i, t): return {a["lemma"]: float(self.w[i][k]) for a in W.actions(t) if (k := self.at.get("?" + a["lemma"])) is not None}
