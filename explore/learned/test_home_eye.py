"""The second eye speaks only where the first is silent; both must believe what is written instead."""
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import home_eye as M  # noqa: E402


class Metric:
    def mentions(self, t):
        return [w for w in t.split() if w in ("frisbee", "toy", "ball")]


class First:
    metric = Metric(); B = staticmethod(float); seen = {i: dict(frisbee=.6) for i in "abcde"}
    def ok(self, i, draft): return lambda t: "ball" not in t and t != draft      # the first eye does not believe a ball
    def use(self, i): return {}


class Home:
    def there(self, i, o): return dict(toy=.9, ball=.9, frisbee=.1)[o]
    together = M.Home.together
    def person(self, i, t): return ("man", "boy") if "man" in t.split() else None


def test_second_eye(monkeypatch):
    v = dict(word="frisbee", edits=dict(re_look="a dog with a toy"), lp={"a dog with a toy": -.5}, pool={"a dog with a ball": -.1, "a dog with frisbee": -.1}); C = dict(a="a dog with a frisbee", b="a dog with a frisbee", c="a man runs", d="a man jumps", e="a man walks"); raw = dict(C, d="a man stands")
    r = M.repair("x", C, raw, {"b", "e"}, First(), Home(), dict(a=v, b=v))
    assert r == dict(a="a dog with a toy", b="a dog with a frisbee", c="a boy runs", d="a man jumps", e="a man walks")      # a: repaired; b, e: the first eye has spoken; d: another repair was made


def test_nothing_believed_keeps_the_caption():
    v = dict(word="frisbee", edits=dict(re_look=""), lp={}, pool={"a dog with a ball": -.1}); assert M.repair("x", dict(a="a dog with a frisbee"), dict(a="a dog with a frisbee"), set(), First(), Home(), dict(a=v)) == dict(a="a dog with a frisbee")


def test_a_sure_first_eye_overrules_the_doubt():
    v = dict(word="frisbee", edits=dict(re_look="a dog with a toy"), lp={"a dog with a toy": -.5}, pool={}); E = First(); E.seen = dict(a=dict(frisbee=.95)); c = dict(a="a dog with a frisbee"); assert M.repair("x", c, c, set(), E, Home(), dict(a=v)) == c
