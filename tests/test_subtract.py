import numpy as np

from lcr import subtract


def claim(cls, action="keep", margin=1.0, kind="thing", word=None, sub=""):
    return dict(cls=cls, kind=kind, word=word or cls, pos=5,
                rec_att=dict(action=action, substitute=sub, s_image_veto=margin, tau_claim=0.0))


SIG = {c: dict(lp=0.0, vis_gain=0.0, entropy=0.0) for c in ("dog", "ball", "grass")}
MODELS = dict(arbiter=dict(mu=[0] * 4, sd=[1] * 4, w=[0, 1, 0, 0, 0]), belief=dict(mu=[0, .5], sd=[1, 1], w=[0, 1, 4]),
              share=dict(mu=[.5], sd=[1], w=[0, 4]))


def test_whole_phrases_go_and_nothing_is_glued():
    c = subtract.candidates
    assert set(c("a dog with a red ball runs on the grass", "ball")) == {"a dog runs on the grass"}
    assert set(c("a man in a black shirt and a hat is smiling", "hat")) == {"a man in a black shirt is smiling"}
    assert "a man in scarf is smiling" in c("a man in a hat and scarf is smiling", "hat")
    assert set(c("a black dog is standing in the grass with a stick in its mouth", "stick")) == {"a black dog is standing in the grass"}
    for text, cls in (("a little boy in a blue jacket is holding a soccer ball", "jacket"), ("two people sit on a red bench and hold a phone", "bench")):
        for t in c(text, cls):
            assert "blue soccer" not in t and "on a phone" not in t


def test_what_belongs_to_the_noun_goes_with_it():
    c = subtract.candidates
    assert set(c("a football player is holding the ball in his right hand", "ball")) <= {"a football player"}
    assert all("on it" not in t for t in c("a man is sitting at a table with a sign on it", "sign"))
    assert all("is while" not in t for t in c("a man in a red uniform is holding a ball while another man watches", "ball"))


def test_unsafe_cuts_are_refused():
    c = subtract.candidates
    assert c("a dog runs on the grass", "dog") == {}                                     # subject
    assert c("a brown dog is sniffing a brown dog", "dog") == {}                         # named twice
    assert c("a man stands in front of a table of food", "table") == {}                  # complement would hang
    assert c("a dog with a ball", "bench") == {}
    assert c("a man in a red uniform is holding a ball while another man watches", "ball") == {}   # verb would go
    assert c("a man is putting a ball in a basket", "basket") == {}                      # 'putting' needs a place
    for t in c("two women in black dresses are walking", "dress"):
        assert t.split()[-1] not in subtract.DANGLING and "black" not in t


def test_subtract_keeps_the_draft_when_every_cut_reads_worse():
    text = "a dog with a red ball runs on the grass"
    assert subtract.subtract(text, "ball", lambda ts: np.zeros(len(ts))) == "a dog runs on the grass"
    assert subtract.subtract(text, "ball", lambda ts: np.array([-9.0] * (len(ts) - 1) + [0.0])) == text


def test_gates():
    row = dict(id="x", draft="a dog with a ball on the grass",
               claims=[claim("dog", "remove", -1), claim("ball", "keep", 1), claim("grass", "remove", -5, kind="stuff")])
    f = lambda g, share: [c["cls"] for c in subtract.flagged(row, SIG, share, MODELS, g)]
    assert f("S-s4", {}) == ["dog"] and f("S-arb", {}) == ["dog"]
    assert f("S-s4bel", {"dog": 1.0}) == [] and f("S-s4bel", {}) == ["dog"]
    assert f("S-bel", {"dog": 1.0}) == ["ball"] and f("S-share", {"dog": 1.0}) == ["ball"]


def test_rename_and_random_twin():
    r = dict(id="x", draft="a dog with a ball", claims=[claim("ball", "replace", -1, sub="umbrella")])
    assert subtract.edit(r, r["claims"], None, replace=True) == "a dog with an umbrella"
    rows = [dict(id=str(i), draft="a dog with a red ball runs on the grass", claims=[claim("ball")]) for i in range(6)]
    bad = {str(i): rows[i]["claims"] if i < 2 else [] for i in range(6)}
    out = subtract.random_twin(rows, {str(i): SIG for i in range(6)}, bad, {"0", "1"}, np.random.default_rng(0),
                               lambda i: lambda ts: np.zeros(len(ts)))
    assert len(out) == 2 and all("ball" not in t for t in out.values())
    drawn = set()                                                      # a fair draw may also pick what the gate flagged
    for seed in range(20):
        drawn |= set(subtract.random_twin(rows, {str(i): SIG for i in range(6)}, bad, {"0", "1"}, np.random.default_rng(seed),
                                          lambda i: lambda ts: np.zeros(len(ts))))
    assert drawn == {str(i) for i in range(6)}
