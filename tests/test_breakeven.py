import runpy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
be = runpy.run_path(str(ROOT / "scripts" / "59_breakeven.py"), run_name="be")


def claim(cls, action, kind="thing"):
    return dict(cls=cls, word=cls, kind=kind, pos=3, rec_att=dict(action=action, substitute="", s_image_veto=0., tau_claim=0.))


class Metric:
    """'dog', 'bench' and 'kite' are COCO objects; 'stick' is not."""
    node, double = dict(dog="dog", bench="bench", kite="kite"), {}
    singular = staticmethod(lambda w: w)


def test_both_arms_spend_the_same_budget_and_only_on_judgeable_words():
    rows = [dict(id="a", draft="a dog with a stick near a bench", claims=[claim("dog", "keep"), claim("stick", "remove"), claim("bench", "remove")]),
            dict(id="b", draft="a dog with a kite", claims=[claim("dog", "keep"), claim("kite", "keep")])]
    s = lambda lp: dict(lp=lp, vis_gain=0., entropy=0.)
    sigs = dict(a=dict(dog=s(-.1), stick=s(-9.), bench=s(-1.)), b=dict(dog=s(-.2), kite=s(-5.)))
    bad, pool = be["flags"](rows, sigs, Metric)
    names = lambda arm: [(i, c["cls"]) for i, cs in bad[arm].items() for c in cs]
    assert names("S-s4") == [("a", "bench")] and names("S-lp") == [("b", "kite")] and len(pool) == 4


def test_rates_and_break_even_agree_with_the_utility():
    table = np.array([[0, 1], [1, 1], [2, 0], [3, 0], [4, 0], [5, 0]])
    r = be["rates"](table, np.array([True, False, True, False, False, False]))
    assert (r["pi"], r["tpr"], r["fpr"]) == (1 / 3, .5, .25) and r["flagged_wrong"] == 1
    pi = be["break_even"](.5, .25)
    assert abs(be["predicted_u"](pi, 2., .5, .25, 1.)) < 1e-12 and be["predicted_u"](pi + .1, 2., .5, .25, 1.) > 0
