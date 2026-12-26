"""Yön U on synthetic data: decision rule, special cases, wording, labels, fit, one dev read. No model and no COCO output.

    OMP_NUM_THREADS=1 LCR_DEVICE=cpu .venv/bin/python -m pytest -q -p no:cacheprovider explore/utility/test_utility.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_utility as fu  # noqa: E402
import utility as u  # noqa: E402
from lcr import guided, subtract, trust  # noqa: E402
from lcr.chair import Chair  # noqa: E402
from lcr.region_evidence import CONFUSION_CLEAN, rival_matrix, set_matrix  # noqa: E402

M = Chair(["dog, puppy", "cat", "horse", "frisbee", "sports ball, ball", "car", "truck", "bus", "person, man", "bench", "chair", "couch"])
T = "a man with a ball is walking a dog near a bench"


def claim(cls, margin=1., action="keep", sub=""):
    return dict(cls=cls, kind=u.KIND[cls], word=cls, pos=1, rec_att=dict(action=action, substitute=sub, s_image_veto=margin, tau_claim=0., s_claim=margin, region_indices=[0], regions=[]))


SIG = dict(lp=0., vis_gain=0., entropy=0.)


def test_keep_substitute_remove_follow_the_larger_value():
    f = lambda pc, pj, L=1.: u.decide(T, [("ball", pc, ("frisbee", pj))], L=L)[0]
    assert f(.6, .55) == T and f(.2, .4) == "a man is walking a dog near a bench" and "a frisbee" in f(.2, .7) and "a frisbee" in f(.6, .7)
    assert f(.6, .1, L=1) == T and f(.6, .1, L=3) != T and f(.4, .1, L=.5) == T and f(.5, .5) == T       # break-even L / (1 + L); ties keep


def test_a_cut_pays_for_the_other_objects_that_leave_with_it(monkeypatch):
    monkeypatch.setattr(u, "operate", lambda text, cls, sub, score: {"cut": "a man is throwing"})
    assert u.decide(T, [("ball", .3, None), ("dog", .9, None), ("bench", .9, None)])[0] == T
    assert u.decide(T, [("ball", .1, None), ("dog", .3, None), ("bench", .4, None)])[0] == "a man is throwing"


@pytest.mark.parametrize("text,cls,new,want", [
    ("two dogs are running on a beach", "dog", "sheep", "two sheep are running on a beach"), ("a dog is running", "dog", "elephant", "an elephant is running"),
    ("a man rides a bike", "bicycle", "unicycle", "a man rides a unicycle"), ("two trucks on the street", "truck", "bus", "two buses on the street"),
    ("a man holds a tennis racket", "racket", "bat", None), ("a man in black pants", "pants", "skirt", None), ("a dog chases a dog", "dog", "cat", None)])
def test_wording_of_a_substitute(text, cls, new, want):
    assert u.swap(text, cls, new) == want


def test_no_duplicate_and_refused_cuts():
    assert "swap" not in u.operate("a dog and a cat run", "dog", "cat", u.NO_MODEL)
    assert not u.reads("a man is riding a skateboard down a paved road", "a man down a paved road")
    assert not u.reads("a woman is sitting on a bench and looking at a phone", "a woman is sitting on looking at a phone")
    assert not u.reads("a woman in a black jacket and white skirt is walking", "a woman in white skirt is walking")
    assert u.reads("a man in a hat and blue shorts walks", "a man in blue shorts walks")


def test_captioner_check_vetoes_a_substitute_and_never_rewards_one():
    s = lambda low: lambda texts: np.array([low if "frisbee" in t else 0. for t in texts])
    f = lambda low, pj: u.decide(T, [("ball", .2, ("frisbee", pj))], s(low))[0]
    assert "frisbee" in f(-.4, .8) and "frisbee" not in f(-.6, .8) and "frisbee" not in f(+9., .4)


def test_scorer_is_s4_for_every_class():
    r = np.random.default_rng(0); n, C = 7, len(u.CLASSES); bundle = dict(mu=[0] * C, sd=[1] * C, tau=[None] + [.5] * (C - 1), rival_weight=2., confusion=CONFUSION_CLEAN)
    prop = dict(embeds=r.normal(size=(n, 4)).astype("f4"), shift=np.zeros(n, "f4"), scale=np.ones(n, "f4")); q = r.normal(size=(C, 4)).astype("f4")
    v = rival_matrix(prop["embeds"] @ q.T, set_matrix(CONFUSION_CLEAN), 2.); X, R = u.Scorer(bundle, q)(prop, [[1, 3], []])
    assert np.allclose(X[1:], v.max(0)[1:] - .5, atol=1e-5) and np.allclose(R[0, 1:], v[[1, 3]].max(0)[1:] - .5, atol=1e-5) and np.isnan(X[0]) and (R[1, 1:] == -np.inf).all()


def world(n=900, strength=2.5, seed=0):
    """Truth drives margin and share. A wrong word is usually a rival of what is there."""
    r = np.random.default_rng(seed); names = CONFUSION_CLEAN["animal"]; pool = ["dog", "cat", "horse"]; rows, sigs, shares, X, R, truth = [], {}, {}, [], [], []
    for i in range(n):
        real = pool[r.integers(3)]; said = real if r.random() > .25 else pool[(pool.index(real) + 1) % 3]
        x = r.normal(-2, 1, len(u.CLASSES)); x[u.CLASS_INDEX[real]] = strength + r.normal(); x[u.CLASS_INDEX[said]] = r.normal(strength if said == real else 0)
        rows.append(dict(id=f"i{i:04d}", draft=f"a man is walking with a {said} in a park", claims=[claim(said, float(x[u.CLASS_INDEX[said]]))]))
        sigs[f"i{i:04d}"] = {said: SIG}; shares[f"i{i:04d}"] = {said: float(np.clip(.5 + .1 * strength * (said == real) + .2 * r.normal(), 0, 1)), real: .3 + .1 * float(r.integers(4)), pool[(pool.index(said) + 1) % 3]: .1 * float(r.integers(4))}
        X.append(x); R.append(x[None]); truth.append({real, "person"})
    return rows, sigs, shares, X, R, truth


OLD = dict(belief=dict(mu=[0, 0], sd=[1, 1], w=[0, 1, 0]), share=dict(mu=[0], sd=[1], w=[0, 1]), arbiter=dict(mu=[0] * 4, sd=[1] * 4, w=[0, 1, 0, 0, 0]))


def test_planted_signal_gives_right_substitutes_and_calibrated_probabilities():
    rows, sigs, shares, X, R, truth = world(); judge = u.Judge(M); ss = u.slots(rows, sigs, shares, X, R, judge)
    rep, models, _ = fu.analyse(rows, ss, truth, judge, OLD, sigs, shares, say=lambda *_: None); full = rep["arms"]["U-full"]
    assert rep["main"] == "U-full" and rep["dev_run"] and full["added"][1] > 5 * full["added"][0] and full["minus_twin"][1] > 0
    assert all(abs(a - b) < .12 for a, b, n in full["claim_calibration"]["bins"] + full["substitute_calibration"]["bins"] if n > 60)
    c = [rep["curve"][f"U-cut L={L:g}"] for L in fu.CURVE]; assert all(a[0] <= b[0] and a[1] <= b[1] for a, b in zip(c, c[1:]))      # nested in L
    assert json.loads(json.dumps(models))["U-full"]["where"] == "look"


def test_no_signal_means_no_dev_run():
    rows, sigs, shares, X, R, truth = world(strength=0); r = np.random.default_rng(1)
    X = [r.normal(size=len(u.CLASSES)) for _ in rows]; shares = {i: {k: float(r.random()) for k in s} for i, s in shares.items()}
    for x, row in zip(X, rows):
        row["claims"][0]["rec_att"]["s_image_veto"] = float(x[u.CLASS_INDEX[row["claims"][0]["cls"]]])
    judge = u.Judge(M); rep, _, _ = fu.analyse(rows, u.slots(rows, sigs, shares, X, [x[None] for x in X], judge), truth, judge, OLD, sigs, shares, say=lambda *_: None)
    assert not rep["dev_run"]


def test_candidates_and_unjudged_words():
    judge = u.Judge(M); draft = "a dog and a man in a jacket"
    row = dict(id="i", draft=draft, claims=[claim("dog", -9), claim("person"), claim("jacket", -9)]); X = np.zeros(len(u.CLASSES)); X[u.CLASS_INDEX["horse"]] = np.nan
    ss = u.slots([row], {"i": dict(dog=SIG, jacket=SIG)}, {"i": {"cat": .3}}, [X], [np.zeros((3, len(X)))], judge); dog, jacket = ss
    assert dog.cand["look"][0] == ["cat"] and dog.cand["sampled"][0] == ["cat"]            # judged rivals only; horse has no threshold
    assert jacket.obj is None and set(jacket.cand["look"][0]) == {"shirt", "sweater"}
    m = dict(claim=dict(mu=[0], sd=[1], w=[0, 1]), cols=[0], where=None); assert u.probabilities(m, jacket)[0] == 1 and u.probabilities(m, dog)[0] < .01
    jacket.s4 = True; assert u.probabilities(m, jacket)[0] < .01


# ------------------------------------------------------------- special cases, on the real half-B drafts (no result is computed)
B = u.config.CACHE / "pipeline" / "A_B_look4_capsig.json"


@pytest.mark.skipif(not B.exists(), reason="half-B records are not here")
def test_old_systems_are_special_cases(monkeypatch):
    monkeypatch.setattr(u, "reads", lambda a, b: True); u._operate_no_model.cache_clear()
    rows, sigs = u.load("A_B_lcr4.json")[:700], u.load(B.name); shares = {i: v["sample"] for i, v in u.load("A_B_look4_cons.json").items()}
    res = u.config.RESULTS; old = dict(json.loads((res / "retell_belief.json").read_text()), arbiter=json.loads((res / "retell_trust.json").read_text()))
    n = len(u.CLASSES); ss = u.slots(rows, sigs, shares, np.zeros((len(rows), n)), [np.zeros((len(r["claims"]), n)) for r in rows], u.Judge())
    belief = lambda s: trust.p_supported(old["belief"], s.x); arb = lambda s: trust.p_supported(old["arbiter"], trust.features(s.claim, sigs[rows[s.row]["id"]]))
    for gate, p in {"S-s4": lambda s: float(not s.s4), "S-bel": belief, "S-s4bel": lambda s: belief(s) if s.s4 else 1., "S-arb": lambda s: arb(s) if s.s4 else 1.}.items():
        ours = {(rows[s.row]["id"], s.claim["cls"]) for s in ss if p(s) < .5}
        theirs = {(r["id"], c["cls"]) for r in rows for c in subtract.flagged(r, sigs[r["id"]], shares[r["id"]], old, gate)}
        assert ours == theirs and theirs, gate
        caps, _ = u.run(rows, ss, lambda s: (p(s), None)); want = {r["id"]: subtract.edit(r, subtract.flagged(r, sigs[r["id"]], shares[r["id"]], old, gate), u.NO_MODEL) for r in rows}
        single = [r["id"] for r in rows if sum((r["id"], c["cls"]) in theirs for c in r["claims"]) == 1]
        assert all(caps[i] == want[i] for i in single), gate                               # several edits: ours takes the largest gain first
    same = checked = 0
    for r in rows:                                                                         # S4 replace = the old rule baseline B1
        c = guided.contradicted(r)
        if len(c) == 1 and c[0]["kind"] == "thing" and c[0]["rec_att"]["action"] == "replace" and (new := u.swap(r["draft"], c[0]["cls"], c[0]["rec_att"]["substitute"])):
            checked += 1; same += new == guided.b1(r).replace("an uni", "a uni") == u.run([r], [u.Slot(0, c[0], [], None, True)], u.s4_prob)[0][r["id"]]
    assert checked and same == checked
    u._operate_no_model.cache_clear()


def test_dev_is_read_once_and_a_stopped_run_resumes(tmp_path, monkeypatch):
    import run_utility as ru
    from lcr import cache, captioner, chair, coco, config
    rows, sigs, shares, X, R, truth = world(300); judge = u.Judge(M); ss = u.slots(rows, sigs, shares, X, R, judge)
    models = {a: u.fit_arm(ss, lambda i, o: o in truth[i], a, judge, min_right=5) for a in u.ARMS}
    for r in rows:
        r["bundle_id"] = "b"
    for k in (0, 1):
        s = tmp_path / f"A_cocodev{k}_lcr4"; name = lambda i: f"cocodev{k}_{int(i[1:]):04d}"
        cache.save_json([dict(r, id=name(r["id"])) for r in rows], Path(f"{s}.json")); cache.save_json({name(i): v for i, v in sigs.items()}, Path(f"{s}_capsig.json"))
        cache.save_json({name(i): dict(sample=v) for i, v in shares.items()}, Path(f"{s}_cons.json")); np.savez(f"{s}_allscores.npz", X=np.array(X), R=np.concatenate(R), start=np.arange(len(rows) + 1))
    (tmp_path / "pipeline").symlink_to(tmp_path)
    monkeypatch.setattr(config, "CACHE", tmp_path); monkeypatch.setattr(ru, "HERE", tmp_path); monkeypatch.setattr(ru, "P", tmp_path); monkeypatch.setattr(coco, "register", lambda: None)
    monkeypatch.setattr(chair.Chair, "load", classmethod(lambda c, p: M)); monkeypatch.setattr(captioner, "Captioner", lambda **k: type("C", (), dict(dev="cpu"))())
    monkeypatch.setattr(cache, "open_blip", lambda s: np.zeros((300, 2, 2), np.float16)); monkeypatch.setattr(subtract, "fluency", lambda cap, emb, texts: np.zeros(len(texts)))
    write = lambda **k: (tmp_path / "utility_model.json").write_text(json.dumps(dict(dict(bundle_id="b", dev_run=True, main="U-full", arms=models), **k)))
    write(dev_run=False)
    with pytest.raises(SystemExit, match="no dev run"):
        ru.main()
    write(); ru.main(["cocodev0"]); first = (tmp_path / "coco_eval_cocodev0_U-full.json").stat().st_mtime_ns
    ru.main(); files = sorted(p.name for p in tmp_path.glob("coco_eval_*.json")); assert len(files) == 20 and (tmp_path / "coco_eval_cocodev0_U-full.json").stat().st_mtime_ns == first
    d = json.loads((tmp_path / "coco_eval_cocodev1_U-full@rand.json").read_text()); assert d["system"] == "U-full@rand" and d["bundle_id"] == "b" and len(d["captions"]) == 300
    write(main="U-cut")
    with pytest.raises(SystemExit, match="another fitted model"):
        ru.main()
