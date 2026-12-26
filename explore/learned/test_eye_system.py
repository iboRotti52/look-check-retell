"""Which word is doubted, and the random twin, on made-up beliefs."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eye_system as M  # noqa: E402
from lcr import chair, coco  # noqa: E402


@pytest.fixture(scope="module")
def metric():
    return chair.Chair.load(coco.ROOT / "chair_synonyms.txt")


def test_the_least_believed_word_is_doubted_and_orange_is_not_judged(metric):
    seen = dict(a=dict(dog=.4, cat=.1, person=.9, orange=0.), b=dict(dog=.9, person=.8), c=dict(dog=.7, car=.9)); rows = dict(a="a man with a dog and a cat in an orange hat", b="a man with a dog", c="a dog in a car")
    J, doubted, twin = M.pick(rows, seen, metric, lambda v: v, np.random.default_rng(0)); assert doubted == {"a": ("cat", .1)} and [o for o, _ in J["a"]] == ["cat", "dog", "person"]; assert len(twin) == 1 and set(twin) <= {"b", "c"} and all(p >= .5 for _, p in twin.values())


def test_a_draft_without_objects_is_left_alone(metric):
    J, doubted, twin = M.pick(dict(a="snow on a hill"), dict(a={}), metric, lambda v: v, np.random.default_rng(0)); assert J == {"a": []} and not doubted and not twin


def test_the_believed_objects_of_the_draft_are_kept():
    seen = dict(dog=.1, bed=.9, man=.9, cat=.8); said = lambda t: frozenset(o for o in seen if o in t.split()); pool = {"a cat sits": -3., "a cat on a bed near a man": -8., "a dog on a bed near a man": -1., "a cat on a bedd near a man": -2.}; real = lambda t: "bedd" not in t
    assert M.choose("a dog on a bed near a man.", "dog", pool, (), seen.get, said, real) == "a cat on a bed near a man"
    assert M.choose("a dog on a bed.", "dog", {}, ("", "an animal on a bed"), seen.get, said, real) == "an animal on a bed" and M.choose("a dog on a bed.", "dog", {}, (), seen.get, said, real) == "a dog on a bed"


def test_only_the_whole_word_tshirt_is_split():
    from lcr import claims
    assert claims.hyphen("a tshirt and a sweatshirt") == "a t - shirt and a sweatshirt"


def test_the_smallest_believed_change_comes_first():
    seen = dict(dog=.1, bed=.9, cat=.8, cup=.2); said = lambda t: frozenset(o for o in seen if o in t.split()); pool = {"a cat on a bed": -3., "a catt on a bed": -1.}; real = lambda t: "catt" not in t; go = lambda *e: M.first("a dog on a bed.", "dog", pool, e, seen.get, said, real)
    assert go("a cat sits on a bed", "on a bed") == "a cat sits on a bed" and go("a cup on a bed", "on a bed") == "on a bed" and go("a catt sits on a bed", "") == "a cat on a bed"
