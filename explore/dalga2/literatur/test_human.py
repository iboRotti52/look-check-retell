"""CPU, no data. .venv/bin/python -m pytest -q explore/dalga2/literatur/test_human.py"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    s = importlib.util.spec_from_file_location(name, HERE / f"{name}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def test_auroc_counts_pairs_and_ties():
    a = load("human").auroc
    assert a([3, 2, 1, 0], [1, 1, 0, 0]) == 1 and a([0, 1, 2, 3], [1, 1, 0, 0]) == 0 and a([1, 1, 1, 1], [1, 0, 1, 0]) == .5
    assert abs(a([2, 1, 1, 0], [1, 1, 0, 0]) - 3.5 / 4) < 1e-9


def test_better_doubter_buys_more_and_keeps_the_bar():
    b = load("bound").buys; q = [b(x) for x in (.7, .8, .9)]
    assert q[0]["faulty_after"] > q[1]["faulty_after"] > q[2]["faulty_after"] and all(x["precision"] >= .41 for x in q)
