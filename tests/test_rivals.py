import numpy as np

from lcr import rivals
from lcr.vocab import CLASSES


def test_rival_of_the_same_kind_wins_and_other_kinds_are_ignored():
    s, b = np.zeros(len(CLASSES)), np.zeros(len(CLASSES)); s[CLASSES.index("horse")], s[CLASSES.index("cow")], s[CLASSES.index("table")] = 1, 3, 9
    assert rivals.difference(s, "horse", b) == -2 and rivals.difference(s, "cow", b) == 2
    b[CLASSES.index("cow")] = 3
    assert rivals.difference(s, "horse", b) == 1


def test_a_class_without_rivals_has_no_opinion():
    assert np.isnan(rivals.difference(np.zeros(len(CLASSES)), "umbrella", np.zeros(len(CLASSES))))
    assert all(c not in [CLASSES[j] for j in r] and r for c, r in rivals.RIVALS.items())
