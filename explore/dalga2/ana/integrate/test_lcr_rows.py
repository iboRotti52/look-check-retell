"""The rows: one repair is the system, the older chain stays beside it, and every row says things once."""
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import lcr_rows as M  # noqa: E402


def test_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(M.Y, "OUT", tmp_path); same = lambda t: {a: t for a in ("system", "onepool", "elsewhere", "no_look", "pool", "cut")}; monkeypatch.setattr(M.Y, "P", tmp_path); monkeypatch.setattr(M.one_repair, "rows", lambda s: dict(system=dict(a="a cup and a cup", b="a man stands in the rain.", c="a cat sits.")))
    (tmp_path / "A_x_lcr4.json").write_text(json.dumps([dict(id=i, draft=t) for i, t in dict(a="a dog on a bed.", b="a man stands in the rain.", c="a cat sits.").items()]))
    (tmp_path / "sys_x.json").write_text(json.dumps(dict(spelt={}, raw={}, rand={}, judged={}, doubted=dict(a=dict(word="dog", text=same("a bed near a wall"))))))
    (tmp_path / "verb_x.json").write_text(json.dumps(dict(b=dict(draft="a man stands in the rain", tell="a man walks in the rain"), c=dict(draft="a cat sits", tell=None))))
    r = M.rows("x"); assert set(r) == {"system", "chain", "words", "rand"} and r["system"] == dict(a="a cup", b="a man walks in the rain", c="a cat sits."); assert r["chain"] == dict(a="a bed near a wall", b="a man walks in the rain", c="a cat sits.") and r["words"]["a"] == "a dog on a bed."
