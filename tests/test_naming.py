import numpy as np

from lcr import naming as N


def score(**kw):
    s = np.zeros(len(N.NAMES)); [s.__setitem__(N.NAMES.index(k.replace("_", " ")), v) for k, v in kw.items()]; return s


def test_only_the_same_sort_competes_and_the_claim_must_lose():
    z = np.zeros(len(N.NAMES))
    assert N.name(score(dog=1, bear=3, laptop=9), "dog", z) == "bear"
    assert N.name(score(dog=3, bear=1, laptop=9), "dog", z) is None
    assert N.name(score(dog=1, bear=3), "dog", score(bear=5)) is None                # after centring the claim wins
    assert N.name(score(dog=1), "person", z) is None


def test_prefix_keeps_number_and_article():
    assert N.prefix("two horses graze in the snow".split(), 1, "cow") == ["two", "cows"]
    assert N.prefix("a brown dog is laying".split(), 2, "bear") == ["a", "brown", "bear"]
    assert N.prefix("a dog in the grass".split(), 1, "elephant") == ["an", "elephant"]
    assert N.prefix("a man with a cellphone".split(), 4, "remote") == ["a", "man", "with", "a", "remote"]
    assert N.prefix("a man on a bus".split(), 4, "dining table") == ["a", "man", "on", "a", "table"]
    assert N.prefix("three dogs run".split(), 1, "sheep") == ["three", "sheep"]
