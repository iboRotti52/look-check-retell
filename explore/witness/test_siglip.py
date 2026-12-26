import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import siglip as S  # noqa: E402


def test_signal_takes_the_better_view_and_centres_the_class():
    j = S.CLASSES.index("dog"); whole, mu = [0.] * len(S.CLASSES), [0.] * len(S.CLASSES); whole[j], mu[j] = -8., -10.
    assert S.signal(dict(whole=whole, crop={}), "dog", mu) == 2. and S.signal(dict(whole=whole, crop=dict(dog=-5.)), "dog", mu) == 5.
