"""Steps compose in the right order and never touch one caption twice."""
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import lcr_rows as M  # noqa: E402


def test_one_repair_per_caption(tmp_path, monkeypatch):
    monkeypatch.setattr(M.Y, "OUT", tmp_path); monkeypatch.setattr(M.choice, "rows", lambda s, R: R); monkeypatch.setattr(M.Y, "P", tmp_path); same = lambda t: {a: t for a in ("system", "onepool", "elsewhere", "no_look", "pool", "cut")}
    (tmp_path / "A_x_lcr4.json").write_text(json.dumps([dict(id=i, draft=t) for i, t in dict(a="a dog on a bed.", b="a man stands in the rain.", c="a cat sits.").items()]))
    (tmp_path / "sys_x.json").write_text(json.dumps(dict(spelt={}, raw={}, rand={}, judged={}, doubted=dict(a=dict(word="dog", text=same("a bed near a wall"))))))
    (tmp_path / "verb_x.json").write_text(json.dumps(dict(b=dict(draft="a man stands in the rain", tell="a man walks in the rain"), a=dict(draft="x", tell="y"), c=dict(draft="a cat sits", tell=None))))
    r = M.rows("x"); assert r["system"] == dict(a="a bed near a wall", b="a man walks in the rain", c="a cat sits.") and r["pool"] == r["system"] and r["words"]["b"] == "a man walks in the rain" and r["no_action"] == dict(a="a bed near a wall", b="a man stands in the rain.", c="a cat sits.")
