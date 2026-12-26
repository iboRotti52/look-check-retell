import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import apply as A  # noqa: E402
from lcr import config  # noqa: E402

D = config.CACHE / "learned"


@pytest.mark.skipif(not (D / "cocofit0.npz").exists() or not A.MODEL.exists(), reason="features are not on this machine")
def test_the_stored_model_gives_the_stored_scores():
    """Features of cocofit0 -> model.pt on the CPU -> the scores that train.py wrote on the GPU."""
    z, S = np.load(D / "cocofit0.npz"), np.load(D / "scores.npz"); assert (z["key"] == S["cocofit0|key"]).all()
    rows = [dict(region=r, query=q, hidden=h, scalars=s) for r, q, h, s in zip(z["region"], z["query"], z["hidden"], z["scalars"])]
    assert np.abs(A.score(A.blocks_of(rows, z["queries"])) - S["cocofit0|all"]).max() < 2e-3
