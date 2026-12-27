"""Text rules of version two, no model."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import infill as I  # noqa: E402

W = "a man with a hat is giving the peace sign".split()


def test_span():
    assert I.span(W, "a man with a hat is giving the thumbs up sign".split()) == (8, 9) and I.span(W, W) is None
    assert I.span("a dog runs".split(), "a brown dog runs".split()) == (1, 1) and I.span("two men sit".split(), "a man sits".split()) == (0, 3)


def test_only_the_gap_changes():
    g = I.gaps(W, 8, 9, [W[:8] + "thumbs up sign with".split(), "another start".split(), W[:8] + ["peace"]])
    assert "a man with a hat is giving the thumbs up sign" in g and " ".join(W) not in g and "a man with a hat is giving the sign" in g
    assert all(t.startswith("a man with a hat is giving the") and t.endswith("sign") for t in g)


def test_rounds_stop_and_never_take_an_unbelieved_caption():
    calls = []
    def fill(i, t, a, b):
        calls.append(t); return {t + " x": -1., t + " y": -2.}, None
    doubt = lambda v: lambda T: [v[len(q.split())] for q in T]
    best, R = I.repair("p", "a b c d", "a b c e", 5., fill, doubt({5: 2., 6: -1.}), lambda q: q + " z"); assert best == "a b c d x x" and len(R) == 2 and calls[1] == "a b c d x"
    assert I.repair("p", "a b c d", "a b c e", 5., fill, doubt({5: 6.}), None)[0] is None      # no candidate is better than the draft: stop
    assert I.repair("p", "a b c d", "a b c d", 5., fill, None, None) == (None, [])


def test_pairs_match_length_and_use_each_believed_caption_once():
    import teach as T
    lp = {"a b c d e": -1., "a b c d e f g": -2., "x b c d e": -1.5, "y b c d e f g": -1.2, "unsure one two three four": -.5}; d = {"a b c d e": -3., "a b c d e f g": -3., "x b c d e": 4., "y b c d e f g": 4., "unsure one two three four": .2}
    assert T.pairs(lp, d) == [("a b c d e f g", "y b c d e f g"), ("a b c d e", "x b c d e")] and T.pairs(lp, dict.fromkeys(lp, 5.)) == []


def test_a_taught_captioner_has_folders_of_its_own(tmp_path, monkeypatch):
    import json

    import taught as T
    monkeypatch.setattr(T, "ROOT", tmp_path); monkeypatch.setattr(T, "SOURCE", tmp_path); old = T.S.OUT, T.I.OUT; (tmp_path / "draft_x.json").write_text(json.dumps({"validation_0001": "a b", "cocodev0_0002": "c d"}))
    try:
        T.use("x"); T.items("x"); assert json.loads((tmp_path / "output/witness/chain_x/items.json").read_text()) == {"validation": {"validation_0001": "a b"}, "cocodev0": {"cocodev0_0002": "c d"}} and T.I.OUT.name == "v2_x"
        T.use(""); assert T.S.OUT.name == "chain" and T.I.OUT.name == "v2"
    finally:
        T.S.OUT, T.I.OUT = old


def test_the_second_question_only_fills_what_the_first_left(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(I, "OUT", tmp_path); monkeypatch.setattr(I.S, "OUT", tmp_path); t, u = "a man sits on a red box", "a man sits on a red bench"; put = lambda n, d: (tmp_path / f"{n}.json").write_text(json.dumps(d))
    put("items", dict(x={"p_1": t, "p_2": t, "p_3": t})); put("doubt", {f"p_{k}|{t}": dict(wrong=w, repair=t) for k, w in ((1, 1.), (2, 1.), (3, -1.))}); put("write", {f"p_{k}|{t}": dict(own=[], edits=dict(re_look="", re_else=""), lp={}) for k in (1, 2)}); put("believe", {f"p_{k}|{t}": 1. for k in (1, 2)}); put("infill_0", {f"p_1|{t}": dict(final=u, rounds=[]), f"p_2|{t}": dict(final=None, rounds=[])}); put("again_0", {f"p_2|{t}": dict(final=u, rounds=[], asked="")})
    R = I.rows("x"); assert R["infill"] == {"p_1": u, "p_2": t, "p_3": t} and R["infill+"] == {"p_1": u, "p_2": u, "p_3": t}


def test_a_person_who_leaves_is_replaced_evenly_and_pictures_keep_two_people():
    from itertools import combinations

    import human
    P = list(combinations(range(1, 6), 2)); items = [dict(item=str(n), people=P[n % 10]) for n in range(100)]; new = human.share(items, 2)
    assert all(len(set(t["people"])) == 2 and 2 not in t["people"] for t in new) and all(set(a["people"]) - {2} <= set(b["people"]) for a, b in zip(items, new)) and {p: sum(p in t["people"] for t in new) for p in (1, 3, 4, 5)} == {1: 50, 3: 50, 4: 50, 5: 50}
