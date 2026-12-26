"""The exam step of the plain chain on made-up parts: names, Look's count, the fault share, the lock."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import exam_witness as M  # noqa: E402


def test_rounds_of_the_test_have_names_of_their_own():
    a, b = M.rounds(False), M.rounds(True); assert not set(a) & set(b) and a["final_chain_test_ours"] == a["all_chain_test_faults"] == ["test"] and a["final_chain_test_git"] == ["test-git"] and len(a["final_chain_test_coco"]) == 5


def test_place_counts_only_rewrites_that_differ(tmp_path, monkeypatch):
    monkeypatch.setattr(M.WS, "OUT", tmp_path); put = lambda n, d: (tmp_path / f"{n}.json").write_text(json.dumps(d)); w = lambda a, b: dict(edits=dict(re_look=a, re_else=b), lp={})
    put("items", dict(x={"1": "t", "2": "t", "3": "t", "4": "t"})); put("write", {"1|t": w("a", "b"), "2|t": w("a", "a"), "3|t": w("a", "t"), "4|t": w("", "b")}); put("believe", {"1|a": -1., "1|b": 2., "2|a": -1., "3|a": 1., "3|t": -1., "4|b": -1.})
    r = M.place(["x"]); assert (r["pictures"], r["look"], r["elsewhere"], r["only_look"], r["only_elsewhere"], r["p_two_sided"]) == (2, 1, 0, 1, 0, 1.)      # the draft itself is no rewrite


def test_fault_share_of_a_plain_random_sample():
    z = dict.fromkeys(M.E.KINDS, 0); K = [dict(letters=dict(B0="A", LCR="A", T="B", rewrite="B"))] * 4; L = {str(n): dict(A=dict(z, object=int(n < 3)), B=z) for n in range(1, 5)}; r = M.faults(K, L)
    assert r["faulty_percent"]["B0"][0] == 50 and r["faulty_percent"]["T"] == [0, 0, 0] and r["T_minus_LCR"][0] == -50 and r["kinds"]["LCR"]["object"] == 2


@pytest.mark.parametrize("step", ["items", "score", "make", "read"])
def test_nothing_of_the_test_opens_before_the_freeze(step):
    if (M.config.RESULTS / "retell_frozen.json").exists():
        pytest.skip("frozen")
    r = subprocess.run([sys.executable, str(HERE / "exam_witness.py"), step], capture_output=True, text=True, cwd=HERE.parents[1]); assert r.returncode and "test data is read once" in r.stderr
