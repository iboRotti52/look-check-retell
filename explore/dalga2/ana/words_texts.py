"""Flickr8k validation with the word and action eye continued on Flickr8k (home_words.py).   python words_texts.py [sheets]  CPU
Two places are read apart: act = the action step with this eye, say = this eye also ranks the believed candidates; both = both. Against the two-eyed system as it is."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "")]
import exam_judge as J  # noqa: E402
import lcr_rows as L  # noqa: E402
from lcr import cache, coco, config, data, metrics  # noqa: E402

coco.register(); NEW = config.CACHE / "learned/own/words"; J.source(True); VERB = L.Y.OUT / "own_words"; n, T = L.Y.C.words, {}
VS, HE, O = L.verb_system if hasattr(L, "verb_system") else __import__("verb_system"), L.home_eye, L.one_repair


def eye():
    keep = VS.config; VS.config = type("C", (), dict(CACHE=NEW.parents[2])); e = VS.Eye("validation", "own/words"); VS.config = keep; return e


def rows(stem, act, say):
    """lcr_rows.rows with the other eye in either place"""
    E0, load, base = O.Belief, cache.load_json, eye()

    class Belief(E0):
        def __init__(self, images):
            super().__init__(images); self.first = self.eye; self.eye = base if act else self.first; self.ranker = base if say else self.first

        def use(self, i):
            return {w: float(self.ranker.p[i][k]) for w, k in self.ranker.at.items() if w[0] != "?"}
    O.Belief = Belief
    if act:
        cache.load_json = lambda p: load(VERB / Path(p).name) if Path(p).name.startswith("verb_") else load(p)
    try:
        return L.rows(stem)["system"]
    finally:
        O.Belief, cache.load_json = E0, load


for s in ("validation", "validation-git"):
    raw = {r["id"]: r["draft"] for r in cache.load_json(L.Y.P / f"A_{s}_lcr4.json")}; S = L.rows(s)["system"]; R = {a: rows(s, *k) for a, k in dict(same=(0, 0), act=(1, 0), say=(0, 1), both=(1, 1)).items()}; assert R["same"] == S, "the unchanged system must come back"
    ref = {i: data.references(i) for i in raw}; print(s, {a: (sum(n(c[i]) != n(S[i]) for i in raw), round(metrics.caption_scores(c, ref)["CIDEr"], 4)) for a, c in R.items()}, "(captions that differ from the system, CIDEr)")
    T |= {f"{s}:{'act' if n(R['act'][i]) != n(S[i]) else 'say'}|{i}": dict(B0=n(raw[i]), LCR=n(S[i]), both=n(R["both"][i])) for i in raw if n(R["both"][i]) != n(S[i])}
cache.save_json(T, HERE / "words_texts.json"); print(len(T), "captions to judge")
for k in list(T)[::max(len(T) // 20, 1)]:
    print("  ", k.split("|")[0], T[k]["LCR"], "=>", T[k]["both"])
if len(sys.argv) > 1:
    import named
    named.fetch = lambda ids: None; J.J.make("final_words", str(HERE / "words_texts.json"), "B0", "LCR", "both")
