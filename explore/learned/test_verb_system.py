"""The action step on made-up beliefs."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import verb_system as M  # noqa: E402
from lcr import chair, coco  # noqa: E402

metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt")


class Eye:
    def __init__(self, true, used=1.):
        self.t, self.u, self.at = true, used, {f"?{v}": 0 for v in true}

    def true(self, i, v):
        return self.t.get(v)

    def used(self, i, v):
        return self.u


def test_a_verb_is_doubted_only_against_a_believed_rival_of_a_living_subject():
    low = dict(stand=.05, walk=.9, sit=.1); d = M.doubt(Eye(low), "x", "a man is standing in the rain", metric)
    assert d["lemma"] == "stand" and d["at"] == 3 and d["rivals"] == [("walk", .9)]
    assert M.doubt(Eye(low), "x", "a clock tower stands in a street", metric) is None and M.doubt(Eye(dict(low, walk=.4)), "x", "a man is standing in the rain", metric) is None
    assert M.doubt(Eye(low, .05), "x", "a man is standing in the rain", metric) is None and M.doubt(Eye(dict(low, stand=.3)), "x", "a man is standing in the rain", metric) is None


def test_the_rival_takes_the_form_of_the_doubted_word():
    assert [M.inflect("walk", w) for w in ("standing", "stands", "stand", "stood")] == ["walking", "walks", "walk", None]
    assert M.inflect("ride", "standing") == "riding" and M.inflect("fly", "stands") == "flies" and M.inflect("sit", "stand") == "sit" and M.inflect("carry", "holds") == "carries"
    for v in (*M.V.BODY, *M.V.HANDS):                                       # every form that is written reads back as its verb
        for like in ("standing", "stands"):
            assert M.W.lemma(M.inflect(v, like)) in (v, None), (v, like)


def test_a_rival_that_is_already_told_of_somebody_else_is_no_evidence():
    low = dict(look=.05, eat=.9); assert M.doubt(Eye(low), "x", "a woman is eating a pizza while another woman looks on", metric) is None
    assert M.doubt(Eye(low), "x", "a woman looks at a pizza", metric)["rivals"] == [("eat", .9)]


def test_a_verb_form_inside_a_name_is_no_action():
    low = dict(swim=.01, slide=.01, shop=.01, stand=.01, walk=.9, play=.9)
    for t in ("a boy in blue swim trunks holds a bucket", "a boy plays in a water slide", "a woman near a swimming pool", "a man with a shopping bag"):
        assert M.doubt(Eye(low), "x", t, metric) is None, t
    for t in ("a man and a woman stand under an umbrella", "a group of people stand on the grass", "a giraffe standing in the middle of a road"):
        assert M.doubt(Eye(low), "x", t, metric)["lemma"] == "stand", t
