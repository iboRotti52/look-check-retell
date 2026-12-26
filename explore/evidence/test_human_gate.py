"""Rota 2 on synthetic data: labels, gate interface, planted signal, null, conformal bound. No model, no COCO file.

    OMP_NUM_THREADS=2 LCR_DEVICE=cpu .venv/bin/python -m pytest -q explore/evidence/test_human_gate.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_human_gate as fh  # noqa: E402
import human_gate as hg  # noqa: E402
from lcr import subtract  # noqa: E402
from lcr.chair import Chair  # noqa: E402

M = Chair(["dog, puppy", "sports ball, ball", "tennis racket, racket", "baseball bat", "handbag, purse", "wine glass", "cat", "hot dog", "person, man", "horse", "car"])


def claim(cls, margin=1., action="keep", kind="thing", word=None):
    return dict(cls=cls, kind=kind, word=word or cls, pos=1, rec_att=dict(action=action, substitute="", s_image_veto=margin, tau_claim=0., s_claim=margin,
                regions=[dict(box=[0, 0, .5, .5], excess=.3, attention_weight=.6)]))


SIG = dict(lp=0., vis_gain=0., entropy=0.)


@pytest.mark.parametrize("draft,cls,want", [("a man with a tennis racket", "racket", "tennis racket"), ("a man swings a baseball bat", "bat", "baseball bat"),
                                            ("a man holds a bat", "bat", None), ("a man with a purse", "bag", "handbag"), ("a man with a bag", "bag", None),
                                            ("two dogs run", "dog", "dog"), ("a man in glasses", "glasses", None)])
def test_word_to_coco_object(draft, cls, want):
    assert hg.coco_object(draft, dict(cls=cls), M) == want


def test_table_labels_like_chair():
    rows = [dict(id="i", draft="a dog chases a ball near a cat and a horse", claims=[claim(c) for c in ("dog", "ball", "cat", "horse")] + [claim("grass", kind="stuff")])]
    t = fh.claim_table(rows, {"i": {c: SIG for c in ("dog", "ball", "cat", "horse", "grass")}}, {"i": {"dog": .9}}, lambda i: dict(objects=["dog", "cat"], captions=["a puppy", "a ball"]), M)
    assert {x["obj"]: (x["present"], x["named"], x["right"]) for x in t} == {"dog": (True, True, True), "sports ball": (False, True, True), "cat": (True, False, True), "horse": (False, False, False)}
    assert t[0]["share"] == .9 and t[1]["share"] == 0
    with pytest.raises(KeyError):                             # an unfinished sample file must not read as 'never sampled'
        fh.claim_table(rows, {"i": {"dog": SIG}}, {}, lambda i: dict(objects=[], captions=[]), M)


def gate(**k):
    return dict(human=dict(labelled_classes=["dog", "ball", "cat"], gates={"S-human": dict(dict(features=["margin"], mu=[0], sd=[1], w=[0, 1], threshold=.5, max_flags=3, unlabelled="same"), **k)}))


def test_gate_has_the_interface_of_subtract_flagged():
    row = dict(id="x", draft="a dog and a ball and a fence and grass", claims=[claim("dog", -1), claim("ball", 2), claim("fence", -3), claim("grass", -9, kind="stuff")])
    sig = {c: SIG for c in ("dog", "ball", "fence", "grass")}; f = lambda g: [c["cls"] for c in hg.flagged(row, sig, {}, g, "S-human")]
    assert f(gate()) == ["dog", "fence"] and f(gate(unlabelled="s4")) == ["dog"] and f(gate(unlabelled="skip")) == ["dog"]
    assert f(gate(max_flags=1)) == ["fence"]
    row["claims"][2]["rec_att"]["action"] = "remove"; assert f(gate(unlabelled="s4")) == ["dog", "fence"]
    with pytest.raises(ValueError, match="vqa_word"):
        hg.flagged(row, sig, {}, gate(features=["vqa_word"]), "S-human")
    seen = hg.with_witness(sig, {"dog": .1}); assert seen["dog"]["vqa_word"] == .1 and "vqa_word" not in SIG


def test_dev_driver_runs_once_and_writes_both_systems(tmp_path, monkeypatch):
    import json
    import run_human_gate as rg
    from lcr import cache, captioner, coco, config
    text = "a man in a hat plays with a red ball and a dog on the grass"
    rows = [dict(id=f"cocodev0_{i:04d}", draft=text, bundle_id="b", claims=[claim("dog", 2), claim("ball", -2 if i < 2 else 2)]) for i in range(8)]
    for n, o in (("", rows), ("_capsig", {r["id"]: dict(dog=SIG, ball=SIG) for r in rows}), ("_cons", {r["id"]: dict(sample={}) for r in rows})):
        cache.save_json(o, tmp_path / f"A_cocodev0_lcr4{n}.json")
    monkeypatch.setattr(rg, "HERE", tmp_path); monkeypatch.setattr(rg, "P", tmp_path); monkeypatch.setattr(coco, "register", lambda: None)
    monkeypatch.setattr(captioner, "Captioner", lambda **k: type("C", (), dict(dev="cpu"))()); monkeypatch.setattr(cache, "open_blip", lambda s: np.zeros((8, 577, 768), np.float16))
    monkeypatch.setattr(subtract, "fluency", lambda cap, emb, texts: np.zeros(len(texts)))
    g = dict(gate()["human"], bundle_id="b", dev_run=False); (tmp_path / "human_gate.json").write_text(json.dumps(g))
    with pytest.raises(SystemExit, match="no dev run"):
        rg.main(["cocodev0"])
    (tmp_path / "human_gate.json").write_text(json.dumps(dict(g, dev_run=True))); rg.main(["cocodev0"])
    real, twin = (json.loads((tmp_path / f"coco_eval_cocodev0_{n}.json").read_text()) for n in ("S-human", "S-human@rand"))
    changed = [i for i, t in real["captions"].items() if t != text]
    assert changed == ["cocodev0_0000", "cocodev0_0001"] and all("ball" not in real["captions"][i] for i in changed) and set(twin["captions"]) == {r["id"] for r in rows}
    with pytest.raises(SystemExit, match="already read once"):
        rg.main(["cocodev0"])


def synthetic(n=1500, seed=0, strength=2.5):
    """Truth drives `margin` and `share`; being named is driven by salience, which drives `lp` only."""
    r = np.random.default_rng(seed); img = np.repeat(np.arange(n), 2); m = len(img); right = r.random(m) > .15; sal = r.normal(size=m)
    named = right & (sal > 0); present = right; e = lambda: r.normal(size=m)
    F = dict(img=img, right=right, present=present, named=named, obj=r.choice(list("abcdef"), m), cls=r.choice(["dog"], m), margin=strength * right + e(), share=strength * right + e(),
             lp=sal + .3 * e(), vis_gain=e(), entropy=e(), region_margin=e(), look_excess=e(), look_weight=e(), look_area=e(), vqa_word=e())
    F.update({"S-s4": F["margin"] < 0, "S-bel": F["lp"] < -1}); return F, n, np.repeat(np.arange(3), n // 3)


def test_planted_signal_is_found_and_the_small_model_is_chosen():
    F, n, sh = synthetic(); rep, gates = fh.analyse(F, n, sh, say=lambda *_: None)
    assert rep["chosen"] == "belief" and rep["dev_run"] and rep["gates"]["belief"]["U"] > 0 and rep["leave_class_out"]["belief"]["U"] > 0
    lp = rep["signals"]["lp"]
    assert lp["MENTION"][0] > .8 and abs(lp["all"][0] - .5) < .05
    assert lp["RIGHT"][0] < .4            # NOT .5: unnamed-but-present claims are selected for low salience, so RIGHT punishes `lp`
    assert gates["S-human"]["features"] == ["margin", "share"] and gates["S-human-a5"]["threshold"] >= gates["S-human-a2"]["threshold"]
    assert rep["label_mattered"]                              # fitted to `named`, a gate removes unnamed but right objects


def test_no_signal_means_no_dev_run():
    F, n, sh = synthetic(strength=0); assert not fh.analyse(F, n, sh, say=lambda *_: None)[0]["dev_run"]


def test_few_errors_restrict_the_models():
    F, n, sh = synthetic(300); assert set(fh.analyse(F, n, sh, say=lambda *_: None)[0]["gates"]) == set(fh.SMALL)


def test_conformal_bound_holds_on_average():
    share = []
    for s in range(200):
        r = np.random.default_rng(s); img = np.repeat(np.arange(1500), 2); right = r.random(3000) > .15; p = 1 / (1 + np.exp(-(2 * right + r.normal(size=3000))))
        a, b = img < 500, img >= 500; t = fh.conformal(p[a], right[a], img[a], 500, .05); fl = np.zeros(b.sum(), bool) if t is None else fh.cap_flags(p[b], img[b], t)
        share.append((fl & right[b]).sum() / right[b].sum())
    assert .02 < np.mean(share) <= .051
    assert fh.conformal(np.array([.1, .9]), np.array([True, True]), np.array([0, 1]), 2, .05) is None                # too little data: no promise


def test_flags_are_capped_and_nested():
    r = np.random.default_rng(1); img = r.integers(0, 40, 300); p = r.random(300); prev = np.zeros(300, bool)
    for t in np.linspace(0, 1, 21):
        f = fh.cap_flags(p, img, t); assert not (prev & ~f).any() and np.bincount(img[f], minlength=40).max(initial=0) <= 3; prev = f
