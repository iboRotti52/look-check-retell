"""CHAIR object hallucination metric (Rohrbach et al., EMNLP 2018, arXiv 1809.02156) in Python 3.

CHAIR_i = hallucinated object mentions / object mentions; CHAIR_s = captions with a hallucinated object / captions.
An object is hallucinated if neither COCO's instance annotations nor any reference caption of the image has it.

The rules follow the authors' `utils/chair.py`, https://github.com/LisaAnne/Hallucination at commit 6e4d33c4
(README: "BSD 2-Clause license"; the repository has no licence file). The synonym list `data/synonyms.txt` is read
from a pinned download (scripts/55_coco_chair.py prepare), not copied into this repository.

Deliberate differences, all outside the metric's definition:
- Singular forms. The authors use `pattern.en.singularize` (Python 2). Here a word is reduced only if that yields a
  word of the synonym list. `pattern` turns "bus" into "bu", so the authors' code never sees a singular bus.
- Entries are stripped and lower-cased. The authors' file has double spaces that leave " motor bike" and
  " cheesecake" unmatched, and "iPhone" never matches lower-cased text.
Published CHAIR tables are therefore close to, but not exactly, on this scale.
"""
from __future__ import annotations

from functools import lru_cache

import nltk

from . import config

nltk.data.path.insert(0, str(config.DATA / "nltk"))

DOUBLE_WORDS = ("motor bike", "motor cycle", "air plane", "traffic light", "street light", "traffic signal",
                "stop light", "fire hydrant", "stop sign", "parking meter", "suit case", "sports ball", "baseball bat",
                "baseball glove", "tennis racket", "wine glass", "hot dog", "cell phone", "mobile phone", "teddy bear",
                "hair drier", "potted plant", "bow tie", "laptop computer", "stove top oven", "home plate",
                "train track")
ANIMALS = "bird cat dog horse sheep cow elephant bear zebra giraffe animal cub".split()
VEHICLES = ("jet", "train")
IRREGULAR = dict(children="child", people="person", geese="goose", mice="mouse", oxen="ox")


def double_word_map() -> dict[str, str]:
    """Two-word phrase -> the word it counts as ('baby bird' is a bird, not a person and a bird)."""
    out = {d: d for d in DOUBLE_WORDS}
    out.update({f"{q} {a}": a for a in ANIMALS for q in ("baby", "adult")})
    out.update({f"passenger {v}": v for v in VEHICLES})
    out.update({"bow tie": "tie", "toilet seat": "toilet"})
    return out


class Chair:
    def __init__(self, synonym_lines):
        self.node = {}                                     # surface form -> COCO class (first entry of its line)
        for line in synonym_lines:
            forms = [s.strip().lower() for s in line.split(",") if s.strip()]
            for f in forms:
                self.node[f] = forms[0]
        self.classes = sorted(set(self.node.values()))
        self.double = double_word_map()
        self.vocab = {w for phrase in (*self.node, *self.double) for w in phrase.split()}
        self.singular = lru_cache(maxsize=None)(self._singular)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(f.read().splitlines())

    def _singular(self, w: str) -> str:
        if w in self.vocab:
            return w
        cand = [IRREGULAR.get(w, "")]
        if w.endswith("men"):
            cand.append(w[:-3] + "man")
        if w.endswith("ves"):
            cand += [w[:-3] + "f", w[:-3] + "fe"]
        if w.endswith("ies"):
            cand.append(w[:-3] + "y")
        if w.endswith("s"):
            cand.append(w[:-1])
        if w.endswith("es"):
            cand.append(w[:-2])
        if w.endswith("sses"):                             # busses
            cand.append(w[:-3])
        return next((c for c in cand if c in self.vocab), w)

    def mentions(self, caption: str) -> list[str]:
        """COCO class of every object mention, in order; repeated mentions are kept, as in the original."""
        ws, out, i = [self.singular(w) for w in nltk.word_tokenize(caption.lower())], [], 0
        while i < len(ws):
            pair = " ".join(ws[i:i + 2])
            out.append(self.double.get(pair, ws[i]))
            i += 2 if pair in self.double else 1
        if "toilet" in out and "seat" in out:              # the seat of a toilet is not a chair
            out = [w for w in out if w != "seat"]
        return [self.node[w] for w in out if w in self.node]

    def ground_truth(self, instances, captions) -> set[str]:
        """Instance category names plus every object the reference captions mention."""
        return {self.node[c] for c in instances} | {m for c in captions for m in self.mentions(c)}

    def counts(self, caption: str, truth: set[str]) -> list[int]:
        """[object mentions, hallucinated mentions, caption hallucinates, true objects, true objects mentioned]"""
        m = self.mentions(caption)
        bad = sum(x not in truth for x in m)
        return [len(m), bad, int(bad > 0), len(truth), len(truth & set(m))]
