import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from labelfree import adapt, expected_gain  # noqa: E402


def test_the_wrong_rate_is_recovered_without_labels_under_prior_shift():
    rng = np.random.default_rng(0); f = lambda x, pi: 1 / (1 + pi / (1 - pi) * np.exp(-2 * x))            # wrong ~ N(-1,1), right ~ N(1,1)
    for true in (.05, .15, .3):
        wrong = rng.random(40000) < true; x = rng.normal(np.where(wrong, -1, 1), 1); q, pi = adapt(f(x, .05), .05)
        assert abs(pi - true) < .01 and np.allclose(q, f(x, pi), atol=1e-6)


def test_expected_gain_counts_doubted_claims_only():
    assert expected_gain(np.array([.2, .9]), {"i": 0}, 1., .5, 100) == 100 * (.8 - .1) / 100


def test_the_reading_needs_coverage_order_and_a_clear_win_over_a_constant():
    from law import reading
    def table(pred):
        U = dict(beam=.8, git=1.5, n1=2.2, n2=4.4)
        return {s: dict(U=U[s], predicted=q, predicted_difference=[U[s] - q - .5, U[s] - q + .5], ci95=[U[s] - .5, U[s] + .5]) for s, q in zip(U, pred)} | dict(constant=.8)
    assert reading(table((.9, 1.2, 2.4, 4.2)), "predicted")["holds"]
    assert not reading(table((.9, 1.2, 1.2, 1.2)), "predicted")["holds"]                 # misses the noisy drafts
    assert not reading(table((.8, .8, .8, .8)), "predicted")["holds"]                    # the constant itself
