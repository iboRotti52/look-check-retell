"""The judge of the test on made-up files: names, sampling, the fault count, no mixing with older rounds."""
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import exam_judge as M  # noqa: E402


def test_rounds_never_use_a_name_of_development():
    r = M.rounds(False); assert r["test_flickr_git"] == ["test-git"] and r["test_coco_beam"] == [f"coco{k}" for k in range(5)] and not set(r) & set(M.rounds(True)) and all(n.startswith("test_") for n in r)


def test_sample_is_fixed_and_as_in_final_judge():
    T = {f"k{i:04d}": i for i in range(500)}; s = M.sample(T); assert len(s) == 200 and s == M.sample(dict(reversed(T.items()))) and M.sample({"a": 1}) == {"a": 1}


def test_faults():
    """One changed caption stands for 10% of all, two unchanged for 90%."""
    z = dict.fromkeys(M.KINDS, 0); K = [dict(B0="x", LCR="y", letters=dict(B0="A", LCR="B")), *[dict(B0="x", LCR="x", letters=dict(B0="A", LCR="A"))] * 2]; L = {"1": dict(A=dict(z, object=1), B=z), "2": dict(A=dict(z, count=1)), "3": dict(A=z)}
    r = M.faults(K, L, .1); assert r["any_fault_percent"]["B0"][0] == 55 and r["any_fault_percent"]["LCR"][0] == 45 and r["any_fault_percent"]["LCR_minus_B0"] == [-10, -10, -10] and (r["repaired"], r["spoiled"], r["changed"]) == (1, 0, 1) and r["kinds"]["count"][0][0] == 45


def test_strata():
    T = {f"i{k:03d}": dict(B0="a", LCR="b" if k < 150 else "a") for k in range(1000)}; q, share = M.strata(T); assert len(q) == 200 and share == .15 and sum(t["B0"] != t["LCR"] for t in q.values()) == 100
    q, share = M.strata({k: t for k, t in T.items() if k > "i130"}); assert len(q) == 200 and sum(t["B0"] != t["LCR"] for t in q.values()) == 19


def test_unpack_never_replaces_a_score(tmp_path, monkeypatch):
    monkeypatch.setattr(M.config, "RESULTS", tmp_path / "results"); (tmp_path / "results").mkdir()
    def archive(x):
        d = tmp_path / x / "results"; d.mkdir(parents=True); (d / "lcr_exam_coco.json").write_text(x); f = tmp_path / f"{x}.tgz"
        with tarfile.open(f, "w:gz") as t:
            t.add(d / "lcr_exam_coco.json", "results/lcr_exam_coco.json")
        return f
    a, b = archive("a"), archive("b"); M.unpack([a], tmp_path / "out"); M.unpack([a], tmp_path / "out"); assert (tmp_path / "results/lcr_exam_coco.json").read_text() == "a"
    with pytest.raises(SystemExit, match="second reading"):
        M.unpack([b], tmp_path / "out")


@pytest.fixture
def judge(tmp_path):
    """A stand-in project with six images on two sheets and a stand-in codex. -> call(mode) returns (exit code, number of calls)"""
    root = HERE.parents[1]; (tmp_path / "explore").mkdir(); L = tmp_path / "explore/learned"; L.mkdir(); [(L / f).write_bytes((HERE / f).read_bytes()) for f in ("astra_judge.sh", "JUDGE.md")]; (tmp_path / ".venv").symlink_to(root / ".venv"); d = tmp_path / "output/judge/final_x"; (d / "sheets").mkdir(parents=True); [(d / f"sheets/0{k}.jpg").write_text("") for k in (1, 2)]; (d / "key.json").write_text(json.dumps(dict(items=[dict(printed=dict(A="a", B="b"))] * 6)))
    c = tmp_path / "bin/codex"; c.parent.mkdir(); c.write_text(f"""#!/usr/bin/env python3
import json, os, re, sys
out, (lo, hi) = sys.argv[sys.argv.index("-o") + 1], map(int, re.search(r"images #(\\d+) to #(\\d+)", sys.stdin.read()).groups()); open({str(tmp_path / 'calls')!r}, "a").write("x")
mode = os.environ["MODE"]
if mode == "limit" and lo == 5: print("You've hit your usage limit."); sys.exit(1)
open(out, "w").write("no" if mode == "text" and lo == 5 else json.dumps({{str(n): {{l: dict(absent=0, broken=0, **({{}} if mode == "keys" and lo == 5 else dict(score=1))) for l in "AB"}} for n in range(lo, hi + 1)}}))
"""); c.chmod(0o755)

    def call(mode):
        (tmp_path / "calls").write_text(""); r = subprocess.run(["bash", str(L / "astra_judge.sh"), "final_x", "1"], env=dict(os.environ, MODE=mode, PATH=f"{c.parent}:{os.environ['PATH']}"), capture_output=True, text=True); return r.returncode, len((tmp_path / "calls").read_text())
    call.dir = d; return call


@pytest.mark.parametrize("mode", ["limit", "text", "keys"])
def test_judge_goes_on_where_it_stopped(judge, mode):
    code, _ = judge(mode); assert code != 0 and not (judge.dir / "labels.json").exists(); assert judge("") == (0, 1) and len(json.loads((judge.dir / "labels.json").read_text())) == 6


def test_judge_refuses_answers_to_other_sheets(judge):
    assert judge("")[0] == 0; (judge.dir / "key.json").write_text(json.dumps(dict(items=[dict(printed=dict(A="other", B="b"))] * 6))); assert judge("") == (3, 0)


def test_judge_refuses_labels_of_another_route(judge):
    (judge.dir / "labels.json").write_text("{}"); assert judge("") == (3, 0)


def test_labels_are_taken_only_if_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(M.config, "ROOT", tmp_path); d = tmp_path / "output/judge"; (d / "x").mkdir(parents=True); (d / "x_view").mkdir(); (d / "x/key.json").write_text(json.dumps(dict(items=[dict(printed=dict(A="a", B="b")), dict(printed=dict(A="a"))]))); v = dict(absent=0, broken=0, score=3)
    (d / "x_view/labels.json").write_text(json.dumps({"1": dict(A=v), "2": dict(A=v)}))
    with pytest.raises(SystemExit, match="wrong letters"):
        M.collect_labels("x")
    (d / "x_view/labels.json").write_text(json.dumps({"1": dict(A=v, B=v), "2": dict(A=v)})); M.collect_labels("x"); assert (d / "x/labels.json").exists()


def test_only_coco_pictures_are_fetched():
    assert M.from_coco(["coco3_0001", "test_0094", "cocodev0_0002", "validation_0001"]) == ["coco3_0001", "cocodev0_0002"]
