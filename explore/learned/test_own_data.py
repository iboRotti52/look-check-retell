"""The Flickr8k-only row: things go before people, nothing else changes, and the folder of the main system is put back."""
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import own_data as M  # noqa: E402


def test_things_before_people(tmp_path, monkeypatch):
    raw = dict(a="A dog on a bed.", b="a man on a bike.", c="a woman runs.", d="a cat sits."); same = lambda t: {k: t for k in ("system", "onepool", "elsewhere", "no_look", "pool", "cut")}; (tmp_path / "A_x_lcr4.json").write_text(json.dumps([dict(id=i, draft=t) for i, t in raw.items()])); monkeypatch.setattr(M.Y, "P", tmp_path); monkeypatch.setattr(M, "OUT", tmp_path); monkeypatch.setattr(M.Y, "OUT", Path("main"))
    for part, d in dict(things=dict(a=dict(word="dog", text=same("a sheep on a bed")), b=dict(word="bike", text=same("a man on a horse"))), people=dict(b=dict(word="man", text=same("a boy on a bike")), c=dict(word="woman", text=same("a boy runs")))).items():
        (tmp_path / f"own_{part}").mkdir(); (tmp_path / f"own_{part}/sys_x.json").write_text(json.dumps(dict(spelt={}, raw={}, rand={}, judged={}, doubted=d)))
    assert M.rows("x") == dict(a="a sheep on a bed", b="a man on a horse", c="a boy runs", d="a cat sits.") and M.Y.OUT == Path("main")


def test_the_weights_and_the_two_constants_are_there():
    b = json.loads((M.HERE / "own_data_belief.json").read_text()); assert set(b) == {"things", "people"} and all(len(v) == 2 and v[0] > 0 for v in b.values())
