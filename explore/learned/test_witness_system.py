"""The text rules of the plain chain with the witness (witness_system.py): no model, no picture."""
import json

import pytest
import witness_system as S


def test_changed_word():
    ws = "a man is playing with a dog".split()
    assert S.changed(ws, "a man is training a dog".split()) == 3 and S.changed(ws, ws) is None
    assert S.changed(ws, "two men are playing with a dog".split()) == 0
    assert S.changed(ws, "a young man is playing with a dog".split()) == 0      # an insertion: the word before it
    assert S.changed(ws, "a man is playing with a dog outside".split()) == 6


@pytest.fixture
def stored(tmp_path, monkeypatch):
    t, good, look, other = "a man is riding a brown horse", "a man is sitting on a brown horse", "a woman is riding a brown horse", "a boy is riding a brown horse"
    monkeypatch.setattr(S, "OUT", tmp_path); put = lambda n, d: (tmp_path / f"{n}.json").write_text(json.dumps(d))
    put("items", dict(x={"p_1": t, "p_2": t})); put("doubt", {f"p_1|{t}": dict(wrong=2., repair=look), f"p_2|{t}": dict(wrong=-1., repair=t)})
    put("write", {f"p_1|{t}": dict(at=1, box=None, edits=dict(re_look=look, re_else=other), lp={good: -9., "a dog": -1., look: -7., other: -5.})})
    return put, t, good, look, other


def test_only_a_doubted_caption_changes_and_the_witness_must_believe(stored):
    put, t, good, look, other = stored; b = {f"p_1|{q}": v for q, v in ((good, -1.), (look, -3.), (other, 4.), ("a dog", -5.))}; put("believe", b); R = S.rows("x")
    assert all(c["p_2"] == t for c in R.values()) and R["chain"]["p_1"] == look and R["no_look"]["p_1"] == good and R["elsewhere"]["p_1"] == good and R["rewrite"]["p_1"] == look
    put("believe", {k: 1. for k in b}); R = S.rows("x"); assert R["chain"]["p_1"] == R["rewrite"]["p_1"] == t and R["plain"]["p_1"] == look      # plain has the chain's candidates


def test_all_rows_choose_from_the_same_own_captions(stored):
    """A close-up caption that was also drawn stays among the drawn ones, so what is written at another place cannot change the system (found by a review, 26 December)."""
    put, t, good, look, other = stored; b = {f"p_1|{q}": -1. for q in (good, look, other, "a dog")}; put("believe", b); w = lambda own, e: put("write", {f"p_1|{t}": dict(at=1, box=None, edits=e, own=own, lp={good: -9., look: -7., other: -5.})})
    w([good, other], dict(re_look=look, re_else=other)); a = S.rows("x"); w([good, other], dict(re_look=look, re_else="")); b_ = S.rows("x")
    assert a["chain"]["p_1"] == b_["chain"]["p_1"] == other and a["no_look"]["p_1"] == b_["no_look"]["p_1"] == other and a["plain"]["p_1"] == other
    assert S.sampled(dict(edits=dict(re_look=look, re_else=other), lp={good: -9., other: -5., look: -7.})) == [other, good]      # older parts: the order tells what was drawn


def test_a_lost_part_stops_the_reading(stored):
    put, t, *_ = stored; put("write", {}); put("believe", {})
    with pytest.raises(SystemExit, match="missing"):
        S.rows("x")
