"""The naming step on made-up scores: only the noun changes; uncertain, repeated and (if asked) unrelated names are refused."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import namer as M  # noqa: E402
import probe_report as R  # noqa: E402
from lcr import chair, coco  # noqa: E402

NAMES = ["dog", "sheep", "kite", "pizza"]


@pytest.fixture(scope="module")
def metric():
    return chair.Chair.load(coco.ROOT / "chair_synonyms.txt")


def run(metric, draft, p, **kw):
    n = object.__new__(M.Namer); n.names, n.row, n.metric, n.kind = NAMES, {"x": 0}, metric, dict(dog="animal", sheep="animal", kite="sports", pizza="food"); n.box = np.array([[[.1, .1, .5, .5], [.6, .6, .9, .9]]], np.float32)
    s = np.log(np.array([[p, [.97, .01, .01, .01]]], np.float32)); n.S = dict(eye=s, zero=s); rec = dict(id="x", draft=draft, claims=[dict(cls="dog", rec_att=dict(regions=[dict(box=[.1, .1, .5, .5], attention_weight=1.)]))]); return n(rec, "dog", **kw)


def test_only_the_noun_changes(metric):
    assert run(metric, "a brown dog stands on a hill", [.1, .8, .05, .05])[0] == "a brown sheep stands on a hill"


def test_uncertain_or_believed(metric):
    assert run(metric, "a brown dog stands", [.3, .45, .15, .1])[0] == "" and run(metric, "a brown dog stands", [.9, .05, .03, .02])[0] == ""


def test_no_repeated_name(metric):
    assert run(metric, "a dog next to a pizza", [.1, .05, .05, .8])[0] == ""


def test_siblings(metric):
    assert run(metric, "a dog in the sky", [.1, .05, .8, .05])[0] == "a kite in the sky" and run(metric, "a dog in the sky", [.1, .05, .8, .05], siblings=True)[0] == ""


def test_swap_missing_word(metric):
    assert R.swap("a man walks", "dog", "sheep", metric) == ""
