"""The word eye with a second kind of question for actions, in the same training run: "of the verbs that exclude each other, which one do people write here?"

    python explore/roots/eylem_sayi/rivaleye.py train                      # GPU, resumes; same cost as wordeye.py -> data/cache/learned/rival/tagger.pt
    python explore/roots/eylem_sayi/rivaleye.py apply --split cocofit0 ...  # -> data/cache/learned/rival/tag_<split>.npz
Outputs: the words of wordeye.py, unchanged, then one output "?verb" for every verb with rivals (verbs.py). Target of "?ride": captions with ride or a kin / captions with it or a rival verb.
Weight: the share of captions that say either; a picture on which people are silent about both teaches "?ride" nothing. Silence is not a negative.
"""
import argparse
import collections
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(HERE), str(ROOT / "explore/learned"), str(ROOT), str(ROOT / "scripts")]
import signals as S  # noqa: E402
import tagger as T  # noqa: E402
import verbs as V  # noqa: E402
import wordeye as M  # noqa: E402
import words as W  # noqa: E402
from lcr import cache, coco, config  # noqa: E402

STORE, FEWEST = config.CACHE / "learned/rival", 200


def answers(captions, verbs):
    """(target, weight) of every "?verb" for one picture."""
    q = [{a["lemma"] for a in W.actions(c)} for c in captions]; own = np.array([sum(bool(S.kin(v) & x) for x in q) for v in verbs], np.float32); other = np.array([sum(bool(V.rivals(v) & x) and not S.kin(v) & x for x in q) for v in verbs], np.float32); return own / np.maximum(own + other, 1), (own + other) / len(captions)


def names(rows=None):
    dst = STORE / "names.json"
    if not dst.exists():
        n = collections.Counter(v for r in rows for v in {a["lemma"] for c in r["captions"] for a in W.actions(c)}); STORE.mkdir(parents=True, exist_ok=True); cache.save_json(M.vocabulary(rows) + ["?" + v for v in dict.fromkeys(V.BODY + V.HANDS) if n[v] >= FEWEST], dst)
    return cache.load_json(dst)


def labels(metric=None):
    """As wordeye.labels. In training a "?verb" cell holds target + 2 * (1 + 100 * weight), unpacked by loss(); held-out cells are plain 0/1."""
    fit, Y, held, Yh = M.labels(); verbs = [n[1:] for n in names(fit + held) if n[0] == "?"]
    a = [answers(r["captions"], verbs) for r in fit]; t, w = (np.array([x[k] for x in a], np.float32) for k in (0, 1)); th = np.array([answers(r["captions"], verbs)[0] for r in held], np.float32)
    return fit, np.hstack([Y, t + 2 * (1 + np.rint(100 * w))]).astype(np.float32), held, np.hstack([Yh, (th > .5) * 1.]).astype(np.float32)


def loss(s, y):
    import torch
    coded = y >= 2; w = torch.where(coded, ((y / 2).floor() - 1) / 100, torch.ones_like(y)); t = torch.where(coded, y - 2 * (y / 2).floor(), y); return (torch.nn.functional.binary_cross_entropy_with_logits(s, t, reduction="none") * w).mean()


def install():
    import torch
    from transformers import SiglipVisionModel
    F = torch.nn.functional; T.F = types.SimpleNamespace(binary_cross_entropy_with_logits=loss, scaled_dot_product_attention=F.scaled_dot_product_attention); T.OUT, T.HERE, T.rows_and_labels, T.names = STORE, STORE, labels, lambda metric: names()

    def build():
        torch.manual_seed(415); return T.Tagger(SiglipVisionModel.from_pretrained(T.BACKBONE, revision=T.REVISION), len(names()))
    T.build = build


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train", "apply"]); ap.add_argument("--split", nargs="+"); ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--bs", type=int, default=24); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--lr", type=float, default=2e-4); a = ap.parse_args(); coco.register(); install()
    if a.cmd == "train":
        labels(); T.train(a.epochs, a.bs, a.workers, a.lr)
    else:
        T.apply(a.split, 2 * a.bs, a.workers)
