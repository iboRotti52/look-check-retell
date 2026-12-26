import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offlist_extract as X  # noqa: E402
from lcr import chair, claims, vocab  # noqa: E402

M = chair.Chair(["dining table, table", "knife", "dog", "hot dog", "traffic light, stoplight", "bowl"])


def test_positions_point_at_the_head_word():
    assert X.positions(M, "a hot dog and two knives in a bowl".split()) == {"hot dog": 2, "knife": 5, "bowl": 8}
    assert X.positions(M, "a traffic light".split()) == {"traffic light": 2}


def test_the_word_list_is_extended_for_one_claim_only():
    before = dict(vocab.SURFACE_TO_CLASS), dict(vocab.KIND)
    with X.named("knife", "knife"):
        assert "knife" in {c.cls for c in claims.extract("a man with a knife on a plate")}
    with X.named("dog", "hot dog"):
        assert claims.word_class("dog") == "hot dog"
    assert (vocab.SURFACE_TO_CLASS, vocab.KIND) == before
