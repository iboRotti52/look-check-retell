import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import gatekeeper as K  # noqa: E402
from lcr import trust  # noqa: E402


def test_p_right_is_the_gate_and_falls_back_for_a_single_missing_score():
    g = K.gate(); T = [dict(margin=2., share=.7, learned=4., cls="dog", id="x")] * 60 + [dict(margin=2., share=.7, learned=np.nan, cls="dog", id="y")]
    p = K.p_right(g, T); assert np.isclose(p[0], trust.p_supported(g, [2., .7, 4.])) and np.isclose(p[-1], trust.p_supported(K.gate("clean"), [2., .7]))


def test_missing_scores_stop_the_run():
    with pytest.raises(SystemExit, match="apply.py"):
        K.p_right(K.gate(), [dict(margin=1., share=.5, learned=np.nan)] * 5)
    assert len(K.p_right(K.gate("clean"), [dict(margin=1., share=.5)])) == 1
