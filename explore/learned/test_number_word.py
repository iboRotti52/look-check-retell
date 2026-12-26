"""Only a stated two is questioned, and only its word changes."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import number_word as M  # noqa: E402
from lcr import chair, coco  # noqa: E402

METRIC = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); W = ("two", "three", "several", "group", "dog", "dogs", "ball", "balls", "person", "people")


class Eye:
    at = {w: k for k, w in enumerate(W)}; p = dict(three=np.array([.2, .6, .1, .1, .9, .9, .5, .1, .3, .3]), two=np.array([.7, .1, .1, .1, .9, .9, .5, .1, .3, .3]), many=np.array([.1, .2, .5, .6, .9, .9, .5, .1, .3, .3]))


def test_number():
    q = {i: "Two brown dogs play with a ball." for i in ("three", "two", "many")}; assert M.repair(q, Eye, METRIC, set()) == dict(three="three brown dogs play with a ball", two=q["two"], many="several brown dogs play with a ball") and M.repair(q, Eye, METRIC, {"three", "many"}) == q
    assert M.repair(dict(three="two people sit"), Eye, METRIC, set()) == dict(three="three people sit")


def test_no_statement_no_question():
    for t in ("a dog plays with a ball", "a couple of dogs play", "a pair of dogs play", "three dogs play", "a dog on two legs"):
        assert M.doubt(Eye, "three", t, METRIC) is None, t
