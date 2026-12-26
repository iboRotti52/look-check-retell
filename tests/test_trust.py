import numpy as np

from lcr import guided, trust

M = dict(mu=[0, 0, 0, 0], sd=[1, 1, 1, 1], w=[0, 1, 1, 0, 0])


def claim(cls, action, margin, sub="", kind="thing"):
    return dict(cls=cls, kind=kind, word=cls, pos=5, rec_att=dict(action=action, substitute=sub, s_image_veto=margin, tau_claim=0.0))


def test_fit_recovers_the_direction_and_probability():
    g = np.random.default_rng(0); x = g.normal(size=(4000, 4)); y = g.random(4000) < 1 / (1 + np.exp(-(1 + 2 * x[:, 0])))
    m = trust.fit(x, y)
    assert 1.7 < m["w"][1] / m["sd"][0] < 2.3 and abs(m["w"][2]) < 0.2
    assert abs(np.mean([trust.p_supported(m, r) for r in x]) - y.mean()) < 0.01


def test_arbitration_brakes_confident_claims_and_acts_on_distrusted_ones():
    row = dict(id="x", draft="a dog on a bench", claims=[claim("dog", "remove", -1), claim("bench", "keep", 1)])
    sig = {"dog": dict(lp=3.0, vis_gain=0, entropy=0), "bench": dict(lp=-3.0, vis_gain=0, entropy=0)}
    a = trust.arbitrate(row, sig, M)
    assert guided.contradicted(a) == [] and row["claims"][0]["rec_att"]["action"] == "remove"
    b = trust.arbitrate(row, sig, M, proactive=True)
    assert [c["cls"] for c in guided.contradicted(b)] == ["bench"]


def test_persons_and_skips_are_never_touched():
    row = dict(id="x", draft="a man", claims=[claim("person", "keep", -9, kind="person"), claim("dog", "skip", -9)])
    sig = {c: dict(lp=-9.0, vis_gain=0, entropy=0) for c in ("person", "dog")}
    assert guided.contradicted(trust.arbitrate(row, sig, M, proactive=True)) == []
