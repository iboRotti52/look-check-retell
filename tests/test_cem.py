import numpy as np
import torch

from lcr import evidence, retell


def rec(claim, action, s, tau=-1.0, sub="", alt=""):
    v = dict(keep="supported", replace="contradicted", remove="contradicted")[action]
    return dict(claim=claim, action=action, s_claim=s, tau_claim=tau, substitute=sub, alt=alt, verdict=v,
                regions=[dict(claim=claim, s_claim=s, alt=alt, verdict="supported" if s >= tau else "uncertain")])


def test_withdraw_is_a_consistent_remove_record():
    w = evidence.withdraw(rec("dog", "keep", 1.0))
    assert w["s_claim"] == -3.0 and w["action"] == "remove" and w["verdict"] == "contradicted"
    assert all(t["s_claim"] < w["tau_claim"] and t["verdict"] == "uncertain" for t in w["regions"])
    assert evidence.withdraw(rec("dog", "keep", 1.0))["regions"][0]["claim"] == "dog"


def test_only_the_named_class_changes_and_kappa_follows_detector_margin():
    recs = [rec("dog", "keep", 0.0), rec("ball", "keep", 5.0)]
    out, cls, kappa = evidence.counterfactual(recs, ["dog", "ball"], {"dog"}, {"dog", "ball"}, np.random.default_rng(0))
    assert cls == "dog" and kappa == 0.5 and out[1] is recs[1] and recs[0]["action"] == "keep"
    assert evidence.counterfactual(recs, ["dog", "ball"], {"tree"}, set(), np.random.default_rng(0)) is None
    assert evidence.counterfactual(recs, ["dog", "ball"], {"dog"}, set(), np.random.default_rng(0), trust=False)[2] == 1.0


def test_mislead_swaps_the_true_substitute_for_an_absent_class():
    recs = [rec("ball", "replace", -4.0, sub="frisbee", alt="frisbee")]
    out, cls, kappa = evidence.counterfactual(recs, ["frisbee"], {"frisbee"}, {"frisbee", "dog"}, np.random.default_rng(0))
    assert cls == "frisbee" and kappa == 1.0
    assert out[0]["substitute"] not in ("frisbee", "dog", "ball", "") and out[0]["regions"][0]["alt"] == out[0]["substitute"]
    assert evidence.counterfactual(recs, ["frisbee"], {"frisbee"}, {"frisbee"}, np.random.default_rng(0), kinds=("withdraw",)) is None


def test_margin_loss_reads_the_predicting_step():
    ids = torch.tensor([[0, 3, 2]]); real = torch.zeros(1, 3, 5); cf = torch.zeros(1, 3, 5)
    assert torch.isclose(retell.margin_loss(real, cf, ids, [1], [0.5])[0], torch.tensor(0.5))
    real[0, 0, 3] = 10.0
    assert retell.margin_loss(real, cf, ids, [1], [1.0])[0] == 0
    assert retell.margin_loss(cf, real, ids, [1], [1.0])[0] > 1


def test_withdrawn_target_is_the_same_reference_without_the_phrase():
    from lcr import evidence
    recs = [dict(claim="ball", action="remove"), dict(claim="dog", action="keep")]
    t = evidence.withdrawn_target("a dog with a red ball runs on the grass .", recs, "ball")
    assert t == "a dog runs on the grass ."
    assert evidence.withdrawn_target("a dog with a red ball runs on the grass .", recs, "dog") is None        # kept, not withdrawn
    assert evidence.withdrawn_target("the ball rolls away .", recs, "ball") is None                             # the subject cannot leave
