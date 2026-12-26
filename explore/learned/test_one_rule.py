import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from one_rule import choose, expected  # noqa: E402

says = lambda t: {w for w in t.split() if w in ("dog", "bear", "car")}


def test_expected_gain_counts_leaving_and_arriving_objects():
    assert abs(expected(dict(dog=.2, car=.9), dict(bear=.8, car=.9)) - (.6 + .6)) < 1e-9
    assert expected(dict(dog=.2), dict(dog=.2)) == 0 and expected(dict(dog=.2), dict(sofa=None)) == .6


def test_the_draft_stays_unless_a_caption_is_expected_to_be_better():
    T = {"0": "a dog", "1": "a bear", "2": "a car"}
    assert choose(T, {("0", "dog"): .9, ("1", "bear"): .8, ("2", "car"): .1}, "a dog", says) == ("a dog", 0.)
    assert choose(T, {("0", "dog"): .2, ("1", "bear"): .8, ("2", "car"): .6}, "a dog", says)[0] == "a bear"
