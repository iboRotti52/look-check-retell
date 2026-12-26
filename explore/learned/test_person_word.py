"""One person, one better word, its pronouns; nothing else."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import person_word as M  # noqa: E402


class Eye:
    at = {w: k for k, w in enumerate(M.WORDS)}; p = {"m": np.array([.9, .05, .02, .02]), "?": np.array([.4, .3, .2, .1]), "none": np.array([.04, .001, .001, .001])}


def test_doubt():
    d = lambda i, t: M.doubt(Eye, i, t); assert d("m", "A woman is petting a horse.") == ("woman", "man") and d("m", "a lady sits") == ("lady", "man"); assert d("m", "a man sits") is None and d("m", "a dog sits") is None and d("?", "a girl sits") is None and d("none", "a woman sits") is None      # sure, no person, unsure, nobody writes it
    assert d("m", "a woman and a girl sit") is None and d("m", "a woman in front of people") is None


def test_say():
    s = M.say; assert s("a woman is brushing her teeth", "woman", "man") == "a man is brushing his teeth" and s("a dog looks at the woman and licks her", "woman", "man") == "a dog looks at the man and licks him" and s("a man and his dog look at him", "man", "woman") == "a woman and her dog look at her"
    assert s("a little girl with a kite in her hand", "girl", "woman") == "a woman with a kite in her hand" and s("an old man sits", "man", "boy") == "a boy sits" and s("a young boy runs", "boy", "man") == "a young man runs" and s("the boy runs", "boy", "girl") == "the girl runs"


def test_repair_leaves_the_rest():
    q = dict(m="a woman sits.", none="a woman sits."); assert M.repair(q, Eye, set()) == dict(m="a man sits", none="a woman sits.") and M.repair(q, Eye, {"m"}) == q
