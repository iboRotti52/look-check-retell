import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import analyse as A  # noqa: E402
import second_look as S  # noqa: E402


def test_crops_stay_inside_keep_the_box_and_controls_have_the_same_size():
    rng = np.random.default_rng(0)
    for box in ([.9, .9, 1., 1.], [0, 0, .05, .02], [.3, .3, .5, .6], [0, 0, 1, 1]):
        a = S.crop_box(box, 640, 480); b, ov = S.control_box(a, 640, 480, rng)
        for x0, y0, x1, y1 in (a, b):
            assert x0 >= 0 and y0 >= 0 and x1 <= 640 + 1e-6 and y1 <= 480 + 1e-6
        assert a[0] <= box[0] * 640 + 1e-6 and a[3] >= box[3] * 480 - 1e-6
        assert np.allclose([a[2] - a[0], a[3] - a[1]], [b[2] - b[0], b[3] - b[1]]) and 0 <= ov <= 1
    assert S.crop_box([.5, .5, .51, .51], 640, 480)[2] - S.crop_box([.5, .5, .51, .51], 640, 480)[0] == 96


def synthetic(gain, n=1500, seed=0):
    rng = np.random.default_rng(seed); T = []
    for i in range(n):
        for c in range(2):
            y = rng.random() > .12; area = rng.uniform(.001, .5)
            T.append(dict(id=f"i{i}", cls="dog", right=bool(y), margin=rng.normal(1.5 * y), share=rng.random(), lp=rng.normal(), area=area, log_area=np.log(area),
                          look=rng.normal(gain * y), ctrl=rng.normal(), large=rng.normal(), s4=False))
    return T


def test_decision_finds_a_real_second_look_and_not_an_empty_one():
    r = A.analyse(synthetic(2.), n_boot=200)
    assert r["decision"] == "second look enters the gate" and r["all"]["difference"]["look - ctrl"][1] > 0
    assert r["all"]["wrong_found_at_budget"]["look"] > r["all"]["wrong_found_at_budget"]["base"]
    assert A.analyse(synthetic(0.), n_boot=200)["decision"] == "neither: freeze today's signals"
    assert A.analyse(synthetic(2., n=100), n_boot=50)["decision"].startswith("fewer than 100")


def test_weighted_auroc_matches_the_definition():
    y = np.array([True, False, True, False]); p = np.array([.9, .1, .4, .4])
    assert A.auc(p, y, np.ones(4)) == (1 + 1 + 1 + .5) / 4
