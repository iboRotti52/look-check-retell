"""Which repair fits the picture best? (protocol, "Hangi cümle bu fotoğrafa söylenir?") Among the repairs that Check believes, Retell takes the one that people would most likely write, not the first in order.

    score(caption) = log(fit + .05) + log-probability of the captioner
    fit            = sum over its content words of idf^2 * (share of people who would write the word, by the word eye) / length of its idf vector: the expected overlap with a human caption
Only on captions whose object Check doubts. CPU, no label: candidates and probabilities are stored by eye_system.py, the word eye by rivaleye.py; choice_idf.json was made once from cocofit pictures without labels.
"""
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(ROOT / "explore/roots/eylem_sayi")]
import eye_system as Y  # noqa: E402
import spelling  # noqa: E402
import verb_system as VS  # noqa: E402
import wordeye as M  # noqa: E402
import words as W  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

SHORT, FLOOR, ROWS = 5, .05, dict(system=("re_look", "cut"), no_look=("cut",), elsewhere=("re_else", "cut"))      # the edits that each row may choose from, besides the captioner's own captions


def fit(text, use, idf):
    """use: {word: share of people who write it}; a word that the eye was not taught counts as never used."""
    ws = [w for w in dict.fromkeys(re.findall(r"[a-z]+", text)) if w not in M.FUNCTION]; top = max(idf.values()); a = [idf.get(w, top) for w in ws]
    return sum(x * x * use.get(w, 0.) for x, w in zip(a, ws)) / math.sqrt(sum(x * x for x in a)) if ws else 0.


def choose(pool, ok, use, idf):
    """pool: {caption: log-probability}. The best believed caption, or None."""
    T = [t for t in pool if ok(t)]; return max(T, key=lambda t: math.log(fit(t, use, idf) + FLOOR) + pool[t]) if T else None


def rows(stem, R):
    """R (eye_system.captions) with the choice in every row that repairs by the full order; the old order stays as the row "first"."""
    s = stem.split("-")[0]; D = cache.load_json(Y.OUT / f"sys_{stem}.json"); idf, eye, metric, B, real, C = cache.load_json(HERE / "choice_idf.json"), VS.Eye(s), chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), Y.E.belief(), spelling.lexicon(), Y.C
    z = np.load(config.CACHE / f"learned/tag_{s}.npz"); names = list(map(str, z["names"])); seen = {str(i): dict(zip(names, map(float, x))) for i, x in zip(z["ids"], z["logits"])}; out = {a: dict(R[a]) for a in ROWS}; said = lambda t: set(metric.mentions(t)) - {"orange"}
    for i, v in D["doubted"].items():
        home, use = C.words(R["words"][i]), {n: float(eye.p[i][k]) for n, k in eye.at.items() if n[0] != "?"}
        ok = lambda t: t and t != home and v["word"] not in said(t) and not C.broken(t, home) and spelling.broken(t, real) is None and len(t.split()) >= SHORT and all(B(seen[i][o]) >= .5 for o in said(t)) and all((p := eye.true(i, a["lemma"])) is None or p >= VS.LOW for a in W.actions(t))
        for a, K in ROWS.items():
            out[a][i] = choose(v["pool"] | {e: v["lp"][e] for k in K if (e := v["edits"][k])}, ok, use, idf) or R[a][i]
    return R | out | dict(first=R["system"])
