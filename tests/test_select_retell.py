import runpy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sel = runpy.run_path(str(ROOT / "scripts" / "58_select_retell.py"), run_name="sel")


def rows(rem_h=0, rem_r=0, add_h=0, cider=1.0, n=100):
    m = np.zeros((n, 11)); m[:, 0] = cider
    m[:rem_h, 7] = 1; m[:rem_r, 8] = 1; m[:add_h, 9] = 1; m[:max(rem_h, rem_r, add_h), 6] = 1
    return m


def test_utility_counts_added_errors_against_a_system():
    assert sel["utility"](rows(rem_h=5, rem_r=2, add_h=1)).mean() == 2


def test_choice_respects_every_condition():
    per = {"B0": rows(), "S-s4": rows(rem_h=4), "S-s4@rand": rows(rem_h=1, rem_r=3), "S-arb": rows(rem_h=6), "S-arb@rand": rows(rem_h=7),
           "S-arb+rep": rows(rem_h=6), "LCR-G": rows(rem_h=9, cider=.9), "S-bel": rows(rem_h=20), "LCR-R": rows(rem_h=2), "LCR-A": rows(rem_h=3),
           "S-human": rows(rem_h=50), "ours_cem_lcr4": rows(rem_h=1), "b0plus_s4c_lcr4": rows(rem_h=2)}
    table, best = sel["select"](per, n_boot=50)
    assert best == "S-s4" and {s for s in table if table[s]["eligible"]} == {"S-s4"}      # S-human has no twin yet; the rest are rows


def test_no_positive_system_means_no_choice():
    assert sel["select"]({"B0": rows(), "LCR-G": rows(rem_r=3)}, n_boot=50)[1] is None


def test_every_system_has_the_right_control():
    c = sel["control"]
    assert [c(s) for s in ("S-arb+rep", "S-s4", "LCR-Aplus", "B1", "ours_s4c_lcr4", "ours_cem_lcr4")] == [
        "S-arb@rand", "S-s4@rand", "LCR-R", "LCR-R", "b0plus_s4c_lcr4", "b0plus_s4c_lcr4"]
