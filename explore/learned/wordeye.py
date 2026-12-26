"""The second eye (protocol, "Kelime gözü"): how likely is a person to use this WORD for this picture? Nouns, verbs, numbers, colours; same model and training as tagger.py, other question.

    python explore/learned/wordeye.py train                       # GPU -> data/cache/learned/words/tagger.pt; resumes
    python explore/learned/wordeye.py apply --split cocofit0 ...   # -> data/cache/learned/words/tag_<split>.npz
Vocabulary: words that at least 200 pictures of COCO train2014 got from a person, without function words; "dog" and "dogs" stay two words, so the plural is asked too.
Target: the share of the five human captions that use the word. No image of val2014 is seen.
"""
import argparse
import collections
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE.parents[1] / "scripts")]
import tagger as T  # noqa: E402
from lcr import cache, coco, config  # noqa: E402

FEWEST, STORE = 200, config.CACHE / "learned/words"
FUNCTION = set("a an the of in on at with to and is are be been was were his her its their he she it they them him this that these those there while by from for up down next front as or some other another one's which who has have having had not no very so into onto out off over under near behind between around through along across against above below beside inside outside top side each all both many it's s t image picture photo photograph view close closeup".split()) - {"one"}
words = lambda c: set(re.findall(r"[a-z]+", c.lower())) - FUNCTION


def vocabulary(rows):
    dst = STORE / "vocabulary.json"
    if not dst.exists():
        n = collections.Counter(w for r in rows for w in set().union(*map(words, r["captions"]))); STORE.mkdir(parents=True, exist_ok=True); cache.save_json(sorted(w for w, k in n.items() if k >= FEWEST and len(w) > 1), dst)
    return cache.load_json(dst)


def labels(metric=None):
    """As tagger.rows_and_labels, with the same held-out pictures."""
    from claim_features import train_manifest
    rows = train_manifest(T.IMAGES); V = vocabulary(rows); at = {w: k for k, w in enumerate(V)}; Y = np.zeros((len(rows), len(V)), np.float32)
    for n, r in enumerate(rows):
        for c in r["captions"]:
            Y[n, [at[w] for w in words(c) if w in at]] += 1 / len(r["captions"])
    o = np.random.default_rng(2026).permutation(len(rows)); held, fit = np.sort(o[:T.HELD]), np.sort(o[T.HELD:]); return [rows[i] for i in fit], Y[fit], [rows[i] for i in held], Y[held]


def build():
    import torch
    from transformers import SiglipVisionModel
    torch.manual_seed(415); return T.Tagger(SiglipVisionModel.from_pretrained(T.BACKBONE, revision=T.REVISION), len(cache.load_json(STORE / "vocabulary.json")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train", "apply"]); ap.add_argument("--split", nargs="+"); ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--bs", type=int, default=24); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--lr", type=float, default=2e-4); a = ap.parse_args(); coco.register(); STORE.mkdir(parents=True, exist_ok=True)
    T.OUT, T.HERE, T.build, T.rows_and_labels, T.names = STORE, STORE, build, labels, lambda metric: cache.load_json(STORE / "vocabulary.json")
    T.train(a.epochs, a.bs, a.workers, a.lr) if a.cmd == "train" else T.apply(a.split, 2 * a.bs, a.workers)
