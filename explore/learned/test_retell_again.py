import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retell_again import beliefs, pick  # noqa: E402

said = lambda t: frozenset(w for w in t.split() if w in ("dog", "bear", "car"))


def test_belief_is_one_value_per_object():
    P = beliefs([("dog", -2.), ("dog", 0.), ("car", 3.)]); assert abs(P["dog"] - 1 / (1 + 2.718281828 ** 1)) < 1e-6 and P["car"] > .95


def test_pick_prefers_gain_then_likelihood_and_keeps_a_good_draft():
    P, lp = dict(dog=.2, bear=.9, car=.4), {"a bear": -1., "one bear": -.5, "a scene": -.1}
    assert pick(["a bear", "one bear", "a scene"], P, "a dog", said, lp) == "one bear"
    assert pick(["a scene", "a car"], P, "a dog", said, lp) == "a scene"
    assert pick(["a scene", "a car"], dict(dog=.8, car=.4), "a dog", said, lp) == "a dog"


def test_judge_tally_maps_letters_back():
    from judge import tally
    K = [dict(letters=dict(A="retold", B="draft", C="primary", D="cascade"))]; v = lambda a, s: dict(absent=a, broken=0, score=s); R = tally(K, {"1": dict(A=v(0, 5), B=v(1, 2), C=v(0, 4), D=v(0, 4))})
    assert R["draft"]["absent"] == 1 and R["retold vs primary"]["better"] == 1 and R["primary vs draft"]["better"] == 1


def test_consistent_takes_the_most_probable_believed_caption():
    from retell_again import consistent
    P, lp = dict(dog=.2, bear=.9, car=.4), {"a bear": -1., "a car": -.1, "a scene bear": -2.}
    assert consistent(["a car", "a bear", "a scene bear", "a dog"], P, "a dog", said, lp) == "a bear" and consistent(["a car"], P, "a dog", said, lp) == "a dog"


def test_distinct_judge_prints_each_caption_once():
    import numpy as np
    from judge_distinct import assign, tally
    k = dict(draft="a dog", today="a dog", stack="a bear"); printed, letters = assign(k, ("draft", "today", "stack"), np.random.default_rng(0))
    assert sorted(printed.values()) == ["a bear", "a dog"] and letters["draft"] == letters["today"] != letters["stack"]
    v = lambda a, s: dict(absent=a, broken=0, score=s); J = {"1": {letters["draft"]: v(1, 2), letters["stack"]: v(0, 5)}}
    assert tally([dict(k, letters=letters)], J, ("draft", "today", "stack"))["stack vs today"]["better"] == 1
