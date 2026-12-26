import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from per_claim import doubt_one, locked  # noqa: E402


def rec(cls, action, s, tau=0.):
    return dict(claim=cls, action=action, verdict=dict(keep="supported", keep_elsewhere="uncertain").get(action, "contradicted"), s_claim=s, tau_claim=tau,
                substitute="frisbee" * (action == "replace"), regions=[dict(s_claim=s, verdict="uncertain")])


def test_one_claim_is_doubted_and_every_other_one_is_endorsed():
    recs = [rec("dog", "keep", 2.), rec("ball", "replace", -1.), rec("bench", "remove", -2.), rec("man", "keep", None, None)]
    a = doubt_one(recs, 0)
    assert [r["action"] for r in a] == ["remove", "keep", "keep", "keep"] and a[0]["s_claim"] == -2. and a[1]["s_claim"] == 1.
    b = doubt_one(recs, 1)
    assert b[1] is recs[1] and b[1]["substitute"] == "frisbee" and [r["action"] for r in b] == ["keep", "replace", "keep", "keep"]
    assert b[3] is recs[3] and recs[0]["action"] == "keep"


def test_the_draft_is_locked_up_to_what_attaches_the_doubted_phrase():
    f = lambda t, c: " ".join(locked(t, c))
    assert f("a woman is sitting on a chair with a baby in her lap .", "chair") == "a woman is sitting"
    assert f("a man in a black shirt and a hat is smiling .", "hat") == "a man in a black shirt"
    assert f("a dog runs on the grass .", "dog") == "" and f("a dog runs .", "ball") == ""
    assert f("a brown and black dog is jumping .", "dog") == ""
    assert f("a man is sitting on a red and white bench .", "bench") == "a man is sitting"
