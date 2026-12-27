import json

import placed as P


def test_content_words_cover_things_actions_counts_and_colours():
    ws = "two men in red shirts are riding a horse next to the beach".split()
    assert [ws[j] for j in P.content(ws)] == ["two", "men", "red", "shirts", "riding", "horse", "beach"]


def test_question_names_the_word_and_the_place():
    t = "a man rides a horse"
    assert '"horse"' in P.question("both", t, 4) and "close view" in P.question("both", t, 4) and P.question("both", t, 4) == P.question("other", t, 4) and "close view" not in P.question("photo", t, 4)


def test_doubt_marks_only_the_most_doubtful_word(tmp_path, monkeypatch):
    monkeypatch.setattr(P.S, "OUT", tmp_path); t = "a man rides a horse"; q = "a dog runs"
    (tmp_path / "items.json").write_text(json.dumps(dict(x={"i_0": t, "i_1": q}))); (tmp_path / "places.json").write_text(json.dumps({f"i_0|{t}": {"1": {}, "2": {}, "4": {}}, f"i_1|{q}": {}}))
    (tmp_path / "ask_both.json").write_text(json.dumps({f"i_0|{t}|1": -3., f"i_0|{t}|2": 5.5, f"i_0|{t}|4": 7.})); P.doubt(None); d = json.loads((tmp_path / "doubt.json").read_text())
    assert d[f"i_0|{t}"]["repair"] == "a man rides a something" and d[f"i_0|{t}"]["wrong"] == 2. and P.S.changed(t.split(), d[f"i_0|{t}"]["repair"].split()) == 4 and P.I.span(t.split(), d[f"i_0|{t}"]["repair"].split()) == (4, 5)
    assert d[f"i_1|{q}"]["wrong"] < 0 and d[f"i_1|{q}"]["repair"] == q


def test_auroc():
    assert P.auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1. and P.auroc([1, 1], [0, 1]) == .5
