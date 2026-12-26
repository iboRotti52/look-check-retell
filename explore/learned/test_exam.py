"""The final scorer on made-up files: every frozen file exists, test data stays shut, one row per system."""
import json
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import exam as M  # noqa: E402


def test_every_module_of_the_run_is_frozen():
    f = M.frozen_files(); assert not [x for x in f if not (M.ROOT / x).exists()] and {"explore/learned/spelling.py", "explore/learned/verb_system.py", "explore/roots/eylem_sayi/words.py", "lcr/chair.py", "colab/run_exam.sh"} <= set(f)


def test_test_data_is_shut_before_the_freeze(monkeypatch, tmp_path):
    from lcr import config
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    for a in (["coco"], ["flickr", "--split", "test"], ["flickr", "--split", "test-git"]):
        monkeypatch.setattr(sys, "argv", ["exam.py", *a])
        with pytest.raises(SystemExit, match="after the method is frozen"):
            M.main()


def test_verdict_is_the_registered_test():
    """A system that only repairs spelling beats the drafts, but not @words."""
    d = lambda *x: dict(LCR_U_minus_this=list(x)); V = M.verdict({"B0": d(1.5, .9, 2.1), "LCR@words": d(.1, -.2, .4)}); assert not V["primary"]["holds"] and V["secondary"]["holds"] and V["primary"]["difference"] == [.1, -.2, .4] and "LCR@words" in V["primary"]["test"]


def test_rows_and_drafts_cover_the_same_images(monkeypatch, tmp_path):
    import lcr_rows as R
    import own_data
    monkeypatch.setattr(own_data, "rows", lambda s: dict(a="a dog", b="a cow")); monkeypatch.setattr(M, "P", tmp_path); (tmp_path / "A_x_lcr4.json").write_text(json.dumps([dict(id="a", draft="a dog"), dict(id="b", draft="a cat")]))
    monkeypatch.setattr(R, "rows", lambda s: dict(system=dict(a="a bird", b="a cat"), cut=dict(a="a dog", b="a cat"))); one = json.dumps(dict(captions=dict(a="q", b="r"))); (tmp_path / "retell_eval_x_b0plus_s4c_lcr4.json").write_text(one)
    with pytest.raises(SystemExit, match="retell is missing"):                # a row that was not made stops the scorer
        M.collect(["x"])
    (tmp_path / "retell_eval_x_ours_cemplus_lcr4.json").write_text(one); S = M.collect(["x"]); assert list(S) == ["B0", "LCR", "LCR@cut", "LCR@own_data", "B0+", "retell"] and S["LCR"]["a"] == "a bird" and S["LCR@own_data"]["b"] == "a cow"
