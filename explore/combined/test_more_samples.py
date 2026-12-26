import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from more_samples import groups, jaccard  # noqa: E402


def test_groups_are_disjoint_consecutive_draws():
    h = np.array([[1, 1, 0, 0, 1], [0, 0, 1, 1, 1]], float)
    assert groups(h, 2).tolist() == [[1, 0], [0, 1]]


def test_jaccard():
    assert jaccard(np.array([1, 1, 0], bool), np.array([1, 0, 0], bool)) == .5
