"""The exam for the word eye (explore/learned/wordeye.py), ready before the eye is. CPU, seconds.

    python explore/roots/eylem_sayi/read_words.py [rival]      # reads data/cache/learned/{words,rival}/tag_cocofit{0,1,2}.npz -> read_words{,_rival}.json
    python explore/roots/eylem_sayi/read_words.py fake         # test: a made-up eye that knows the five human captions of the picture (limit of this reading)
Reading: expected use of a word = sigmoid(logit). An action is judged against its RIVALS (what people would write instead), not by its own use: a true word may be rare.
"""
import sys

import numpy as np

import number as N
import signals as S
import verbs as V
import words as W
from lcr import cache, coco, config

SILENT = 1e-3
FORMS = {1: {"one"}, 2: {"two", "couple", "pair"}, 3: {"three"}, 4: {"four", "five", "six", "several", "group", "bunch", "herd", "flock", "crowd", "many", "row"}}


class Eye:
    def __init__(self, fake=False, store="words"):
        self.use = {}
        if fake:
            ids = {e["image"] for e in cache.load_json(S.HERE_JSON)["items"]}; T = {i: [set(W.toks(t)) for t in coco.row(i)["captions"]] for i in ids}; self.names = sorted(set().union(*[w for q in T.values() for w in q])); self.use = {i: np.array([np.mean([w in x for x in q]) for w in self.names]) for i, q in T.items()}
        else:
            for k in range(3):
                z = np.load(config.CACHE / f"learned/{store}/tag_cocofit{k}.npz"); self.names = [str(n) for n in z["names"]]; self.use |= {i: 1 / (1 + np.exp(-x)) for i, x in zip(z["ids"].tolist(), z["logits"].astype(np.float64))}
        self.at = {w: n for n, w in enumerate(self.names)}; self.verb = {}
        for w, n in self.at.items():
            if w[0] != "?" and (v := W.lemma(w)):
                self.verb.setdefault(v, []).append(n)

    def verbs(self, i, group):
        """Expected number of captions-shares that use any form of any verb of the group (at most 1 each)."""
        n = [k for v in group for k in self.verb.get(v, [])]; return float(1 - np.prod(1 - self.use[i][n])) if n else np.nan

    def words(self, i, group):
        n = [self.at[w] for w in group if w in self.at]; return float(1 - np.prod(1 - self.use[i][n])) if n else np.nan


def action(eye, i, v):
    """(own use, use of kin, log ratio of kin to the strongest rival, that rival); nan if the vocabulary lacks the verb and its kin."""
    kin = eye.verbs(i, S.kin(v)); r = {u: x for u in V.rivals(v) if not np.isnan(x := eye.verbs(i, {u}))}; top = max(r, key=r.get) if r else None
    return eye.verbs(i, {v}), kin, np.nan if np.isnan(kin) else float(np.log((kin + SILENT) / ((r[top] if top else 0) + SILENT))), top


def number(eye, i, claim, stated, metric, cls):
    """log ratio of the stated number to the strongest other: number words, and singular against plural forms of the class."""
    n = {k: eye.words(i, f) for k, f in FORMS.items()}; one = [w for w in eye.at if metric.node.get(metric.singular(w)) == cls]; sg, pl = [w for w in one if metric.singular(w) == w], [w for w in one if metric.singular(w) != w or w in W.SAME]; s, p = (np.nan_to_num(eye.words(i, x)) for x in (sg, pl)); n[1] = s; ok = {2, 3, 4} if stated[1] and stated[0] == 2 else {3, 4} if stated[1] else {min(stated[0], 4)}
    own, other = max(np.nan_to_num(n[k]) for k in ok), max(np.nan_to_num(n[k]) for k in n if k not in ok); own = max(own, p) if ok == {2, 3, 4} else own; return float(np.log((own + SILENT) / (other + SILENT))), float(np.log((s + SILENT) / (p + SILENT))) * (1 if ok == {1} else -1)


def main(fake, store):
    coco.register(); m = W.chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); eye = Eye(fake, store); E = [e for e in cache.load_json(S.HERE_JSON)["items"] if e["label"] != "unclear"]; R = {}
    A = [e for e in E if e["kind"] == "action"]; y = [e["label"] == "right" for e in A]; img = [e["image"] for e in A]; q = [action(eye, e["image"], W.lemma(e["word"])) for e in A]
    for k, n in enumerate(("own use", "use of the verb or a kin", "kin against the strongest rival")):
        S.show(f"action: {n}", [x[k] for x in q], y, img, R)
    if any(n[0] == "?" for n in eye.names):                                 # rivaleye.py: the question is asked directly
        d = np.array([eye.use[e["image"]][eye.at[f"?{W.lemma(e['word'])}"]] if f"?{W.lemma(e['word'])}" in eye.at else np.nan for e in A]); S.show("action: ?verb", d, y, img, R); [S.flag(f"action: ?verb below {t}", np.nan_to_num(d, nan=1) < t, y, R) for t in (.05, .1, .2, .3)]
    for t in (0, 1, 2, 3):
        S.flag(f"action: a rival {np.exp(t):.1f} times likelier", [np.nan_to_num(x[2], nan=9) < -t for x in q], y, R)
    C = [e for e in E if e["kind"] == "count" and e["cls"]]; T = {(t["image"], t["source"], t["cls"]): t for t in cache.load_json(N.HERE / "number_edits.json")}; y = [e["label"] == "right" for e in C]; img = [e["image"] for e in C]; q = [number(eye, e["image"], e, W.counts(e["caption"], m)[e["cls"]], m, e["cls"]) for e in C]; box = np.array([np.nan if (t := T.get((e["image"], e["source"], e["cls"]))) is None else np.log((t["p_stated"] + .01) / (1.01 - t["p_stated"])) for e in C])
    S.show("number: number word against the others", [x[0] for x in q], y, img, R); S.show("number: singular against plural", [x[1] for x in q], y, img, R); S.show("number: boxes and the statement", box, y, img, R); S.show("number: boxes + word eye (plain sum)", box + np.array([x[0] + x[1] for x in q]) / 2, y, img, R)
    cache.save_json(R, N.HERE / ("read_words_limit.json" if fake else "read_words.json" if store == "words" else "read_words_rival.json"))
    if not fake:
        for e, x in zip(A, [action(eye, e["image"], W.lemma(e["word"])) for e in A]):
            if np.nan_to_num(x[2], nan=9) < -1:
                print(e["label"], e["phrase"], "->", x[3], "| better:", e["better"])


if __name__ == "__main__":
    main("fake" in sys.argv, "rival" if "rival" in sys.argv else "words")
