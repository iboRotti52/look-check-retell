"""The closed loop on made-up beliefs: an edit is taken only if every object in it is believed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seeing_edits as M  # noqa: E402

SEEN = dict(cat=.9, dog=.1, horse=.2, bed=.8)
said = lambda t: frozenset(o for o in SEEN if o in t.split())
T = dict(obj="dog", cls=None)
POOL = {"a dog sleeps on a bed": -5., "a horse sleeps on a bed": -6., "a cat sleeps on a bed": -9., "a cat lies on the large bed": -12.}


def run(e, loop, pool=POOL):
    return M.repair("a dog sleeps on a bed.", T, e, pool, SEEN.get, said, loop)


def test_an_unbelieved_rewrite_is_refused_only_in_the_loop():
    e = dict(re_look="a horse sleeps on a bed", cut=""); assert run(e, False) == "a horse sleeps on a bed" and run(e, True) == "a cat sleeps on a bed"


def test_the_first_believed_edit_wins():
    assert run(dict(re_look="a cat is on a bed now", cut=""), True) == "a cat is on a bed now"


def test_nothing_consistent_falls_back_to_todays_order():
    assert run(dict(re_look="a horse sleeps on a bed", cut=""), True, {"a dog sleeps on a bed": -5.}) == "a horse sleeps on a bed" and run(dict(re_look="", cut=""), True, {"a dog sleeps on a bed": -5.}) == "a dog sleeps on a bed"
