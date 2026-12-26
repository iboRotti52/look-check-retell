"""The rows: one repair is the system, the older chain stays beside it, and every row says things once."""
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import lcr_rows as M  # noqa: E402


def test_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(M.Y, "OUT", tmp_path); same = lambda t: {a: t for a in ("system", "onepool", "elsewhere", "no_look", "pool", "cut")}; monkeypatch.setattr(M.Y, "P", tmp_path); monkeypatch.setattr(M.one_repair, "Belief", lambda s: type("E", (), dict(eye=None, metric=None, B=float, seen={i: dict.fromkeys(M.rider_word.WHO, 0.) | dict(bicycle=1.) for i in "abc"}))); monkeypatch.setattr(M.person_word, "doubt", lambda eye, i, t: ("cat", "dog") if "cat" in t else None); monkeypatch.setitem(M.person_word.FORMS, "cat", "boy"); monkeypatch.setitem(M.person_word.FORMS, "dog", "boy"); monkeypatch.setattr(M.one_repair, "rows", lambda s: dict(system=dict(a="a cup and a cup", b="a man stands in the rain.", c="a cat sits.")))
    (tmp_path / "A_cocox_lcr4.json").write_text(json.dumps([dict(id=i, draft=t) for i, t in dict(a="a dog on a bed.", b="a man stands in the rain.", c="a cat sits.").items()]))
    (tmp_path / "sys_cocox.json").write_text(json.dumps(dict(spelt={}, raw={}, rand={}, judged={}, doubted=dict(a=dict(word="dog", text=same("a bed near a wall"))))))
    (tmp_path / "verb_cocox.json").write_text(json.dumps(dict(b=dict(draft="a man stands in the rain", tell="a man walks in the rain"), c=dict(draft="a cat sits", tell=None))))
    r = M.rows("cocox"); assert set(r) == {"system", "chain", "words", "rand", "no_person", "no_rider", "no_number"} and r["system"] == dict(a="a cup", b="a man walks in the rain", c="a dog sits") and r["no_person"]["c"] == "a cat sits."; assert r["chain"] == dict(a="a bed near a wall", b="a man walks in the rain", c="a dog sits") and r["words"]["a"] == "a dog on a bed."


def test_the_thing_inside_a_word(tmp_path, monkeypatch):
    monkeypatch.setattr(M.Y, "captions", lambda s: {a: dict(a="a skier jumps.") for a in ("system", "words", "rand")}); monkeypatch.setattr(M.one_repair, "rows", lambda s: dict(system=dict(a="a skier jumps."))); monkeypatch.setattr(M.one_repair, "doubts", lambda s: ({}, {})); monkeypatch.setattr(M.cache, "load_json", lambda f: {}); monkeypatch.setattr(M.person_word, "doubt", lambda eye, i, t: None)
    monkeypatch.setattr(M.one_repair, "Belief", lambda s: type("E", (), dict(eye=None, metric=None, B=float, seen=dict(a=dict.fromkeys(M.rider_word.WHO, 0.) | dict(bicycle=1.))))); r = M.rows("cocox"); assert r["system"]["a"] == r["no_person"]["a"] == r["words"]["a"] == "a bicyclist jumps" and r["no_rider"]["a"] == "a skier jumps."


def test_the_second_eye_is_asked_on_flickr8k_only(tmp_path, monkeypatch):
    (tmp_path / "A_test_lcr4.json").write_text('[{"id": "a", "draft": "a cat."}]'); monkeypatch.setattr(M.Y, "P", tmp_path); monkeypatch.setattr(M.Y, "captions", lambda s: {a: dict(a="a cat.") for a in ("system", "words", "rand")}); real = M.cache.load_json; monkeypatch.setattr(M.cache, "load_json", lambda f: {} if "verb" in str(f) else real(f))
    monkeypatch.setattr(M.one_repair, "rows", lambda s: {a: dict(a="a cat.") for a in ("system", "no_look", "elsewhere", "pool")}); monkeypatch.setattr(M.one_repair, "doubts", lambda s: ({}, {})); monkeypatch.setattr(M.one_repair, "Belief", lambda s: type("E", (), dict(eye=None, metric=None, B=float, seen=dict(a=dict.fromkeys(M.rider_word.WHO, 1.))))); monkeypatch.setattr(M.person_word, "doubt", lambda eye, i, t: None)
    monkeypatch.setattr(M.home_eye, "retold", lambda stem, E: set()); monkeypatch.setattr(M.home_eye, "repair", lambda stem, c, raw, K, E, look="re_look", plain=False, people=True: {i: f"{raw[i]} {look} {plain} {people}" for i in c}); r = M.rows("test"); q = {a: c["a"] for a, c in r.items()}
    assert q["system"] == q["no_rider"] == "a cat. re_look False True" and q["one_eye"] == q["words"] == q["chain"] == "a cat." and q["no_look"] == "a cat. None False True" and q["pool"] == "a cat. None True True" and q["elsewhere"] == "a cat. re_else False True" and q["no_person"] == "a cat. re_look False False"


def test_two_becomes_three_last_and_not_in_a_retold_caption():
    import numpy as np
    from lcr import chair, coco
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); eye = type("Eye", (), {})(); eye.at = {w: k for k, w in enumerate(("two", "three", "several", "group", "dog", "dogs", "person", "people"))}; eye.p = {i: np.array([.2, .5, .3, .1, .9, .9, .5, .5]) for i in "abcd"} | dict(e=np.array([.6, .3, .1, .1, .9, .9, .5, .5]))
    c = dict(a="two dogs run in the snow.", b="two dogs run in the snow.", c="a dog and two people sit", d="a pair of dogs", e="two dogs run"); assert M.number_word.repair(c, eye, metric, {"b"}) == dict(c, a="three dogs run in the snow", c="a dog and three people sit")
