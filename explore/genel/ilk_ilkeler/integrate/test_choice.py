"""The choice looks at the picture, never takes an unbelieved caption, and leaves the old repair where nothing passes."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import choice as M  # noqa: E402

IDF = dict(dog=2., sheep=3., man=1., walking=2.); USE = dict(dog=0., sheep=.8, man=.9, walking=.5); POOL = {"a man walking a dog": -.5, "a man walking sheep": -.6, "a sheep": -.1}


def test_fit():
    assert M.fit("a man walking sheep", USE, IDF) > M.fit("a man walking a dog", USE, IDF) > 0 == M.fit("a the", USE, IDF); assert M.fit("a man zorb", USE, IDF) < M.fit("a man", USE, IDF)


def test_choice():
    assert M.choose(POOL, lambda t: len(t.split()) > 2, USE, IDF) == "a man walking sheep"; assert M.choose(POOL, lambda t: "sheep" not in t, USE, IDF) == "a man walking a dog"; assert M.choose(POOL, lambda t: False, USE, IDF) is None


def test_other_picture_other_choice():
    assert M.choose(POOL, lambda t: len(t.split()) > 2, USE | dict(dog=.9, sheep=0.), IDF) == "a man walking a dog"
