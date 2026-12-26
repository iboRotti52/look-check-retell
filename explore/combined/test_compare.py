import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare as C  # noqa: E402

D = "a dog with a red ball runs on the grass ."


def test_fallback_order_is_text_then_cut_then_draft():
    cut = "a dog runs on the grass"
    assert C.apply(D, "ball", "a dog with a frisbee runs on the grass .", cut) == "a dog with a frisbee runs on the grass"
    assert C.apply(D, "ball", "a brown dog with a ball .", cut) == cut              # the doubted word is still there
    assert C.apply(D, "ball", None, cut) == cut
    assert C.apply(D, "ball", D, D) == D                                            # untouched, punctuation included


def test_one_edit_per_image_on_the_most_doubted_claim():
    T = [dict(id="a"), dict(id="a"), dict(id="b"), dict(id="c")]
    assert C.worst(T, np.array([.4, .1, .6, .49])) == {"a": 1, "c": 3}


def test_pooled_gate_recovers_shared_slopes_and_the_beam_intercept():
    import final_gate as G
    rng = np.random.default_rng(0); n = 6000; src = np.repeat([0, 1], n); X = rng.normal(size=(2 * n, 2))
    z = np.where(src == 0, 2.5, .5) + 1.5 * X[:, 0] - .8 * X[:, 1]
    y = rng.random(2 * n) < 1 / (1 + np.exp(-z)); m = G.fit(X, y, src, [0, 1])
    assert np.allclose(m["w"], [2.5, 1.5, -.8], atol=.15)
    assert abs(G.predict(m, X[src == 0]).mean() - y[src == 0].mean()) < .01        # calibrated on the beam drafts


def test_dev_controls_spend_the_same_budget():
    import dev as V
    drafts = {k: D for k in "abcdef"}
    T = [dict(id=k, cls=c, group=g, lp=lp) for k, l in zip("abcdef", (-3, -1, -2, -5, -4, -6)) for c, g, lp in (("ball", "toy", l), ("grass", "place", -.1))]
    texts = {(t["id"], "ball"): dict(x="a dog runs on the grass", cut="a dog runs on the grass") for t in T}
    todo = {"a": 0, "b": 2}
    new = V.edit(drafts, T, todo, texts, "x"); changed = {i for i in drafts if new[i] != drafts[i]}
    twin = V.random_twin(drafts, T, todo, texts, "x", changed, np.random.default_rng(1))
    assert changed == {"a", "b"} and sum(twin[i] != drafts[i] for i in drafts) == 2
    assert set(V.lowest(T, 2)) == {"f", "d"} and all(T[j]["cls"] == "ball" for j in V.lowest(T, 2).values())


def test_cascade_takes_the_least_forceful_clean_sentence():
    cut = "a dog runs on the grass"; t = dict(re_look="a dog with a ball runs", plus_look="a dog with a white fluffy fluffy fluffy", cut=cut)
    assert C.cascade(D, "ball", t) == cut                                              # word kept, then a loop, then the cut
    assert C.cascade(D, "ball", dict(t, re_look="a dog with a frisbee runs on the grass")) == "a dog with a frisbee runs on the grass"
    assert C.cascade(D, "ball", dict(t, plus_look="a dog", cut=None)) == D             # too short, nothing left: the draft stays
    assert C.broken("a closeup of a bent up of a bent up of a brown animal", D) and not C.broken(cut, D)
    assert not C.broken("a man and a man and a man on a hill", "a man and a man and a man on a rock")


def test_protect_keeps_a_trusted_object_when_the_cut_can():
    d = "a dog with a red ball sits near a bench"; t = dict(plus_look="a dog runs in the snow today", cut="a dog sits near a bench")
    assert C.protect(d, "ball", t, {"dog", "bench"}) == t["cut"] and C.protect(d, "ball", t, {"dog"}) == t["plus_look"]
    assert C.protect(d, "ball", dict(t, cut=None), {"dog", "bench"}) == t["plus_look"]


def test_freeze_compares_file_hashes(tmp_path, monkeypatch):
    import final as Fi
    monkeypatch.setattr(Fi.config, "RESULTS", tmp_path); monkeypatch.setattr(Fi, "digest", lambda: {f: "a" for f in Fi.frozen_files()})
    Fi.cache.save_json(dict(sha256={f: "a" for f in Fi.frozen_files()}), tmp_path / "retell_frozen.json"); Fi.check_frozen(["test", "coco0"])
    Fi.cache.save_json(dict(sha256={f: "b" for f in Fi.frozen_files()}), tmp_path / "retell_frozen.json"); Fi.check_frozen(["cocodev0", "validation"])
    import pytest
    with pytest.raises(SystemExit):
        Fi.check_frozen(["coco0"])


def test_obedience_threshold_balances_gain_on_wrong_and_loss_on_right_claims():
    import numpy as np
    from graded import threshold
    w = np.array([True, True, False, False])
    assert threshold({"CEM+": np.array([1., 1, -1, -1]), "untrained": np.array([0., 1, 0, 0])}, w)[0] == 2 / 3
    assert threshold({"CEM+": np.array([0., 0, -1, -1]), "untrained": np.array([0., 0, 0, 0])}, w)[0] == 1     # obeying never helps


def test_veto_keeps_the_draft_when_the_closer_look_agrees_with_it():
    from compare import veto
    t = dict(re_look="a man sitting on a chair", cut="a man sitting")
    assert veto("a man on a chair", "chair", t) == "a man on a chair"
    assert veto("a man on a chair", "chair", dict(t, re_look="a man sitting on a bench")) == "a man sitting on a bench"
    assert veto("a man on a chair", "chair", dict(t, re_look="chair chair chair chair")) == "a man sitting"


def test_the_freeze_covers_the_primary_model_its_code_and_the_scorer():
    import final as F
    files = F.frozen_files()
    assert len(files) == len(set(files))
    for f in ("data/cache/ckpt/decoder_A.pt", "explore/combined/final.py", "explore/zoom/zoom.py", "lcr/look_v4.py", "explore/evidence/human_gate.py", "scripts/55_coco_chair.py", "colab/run_final2.sh"):
        assert f in files


def test_stratum_mean_uses_only_kept_images():
    import numpy as np
    from final import share
    x, keep = np.array([1., 5., 3.]), np.array([True, False, True])
    assert share(x, keep, np.full((4, 3), 1 / 3)) == [2., 2., 2.]


def test_h1b_drop_and_the_colour_orange():
    import numpy as np
    from h1b import COLOUR, relative_drop
    a, b = np.zeros((2, 11)), np.zeros((2, 11)); a[:, 1] = b[:, 1] = 10; a[:, 2], b[:, 2] = [1, 0], [1, 1]
    r = relative_drop(a, b, np.ones((3, 2)))
    assert r["percent"] == 50 and r["reached"]
    assert COLOUR.sub("", "a man in an orange shirt") == "a man in an shirt" and COLOUR.sub("", "an orange and white cat") == "an and white cat"
    for fruit in ("a plate with a slice of orange on it", "a banana and an orange", "an orange in a bowl", "an orange slice"):
        assert COLOUR.sub("", fruit) == fruit


def test_a_gate_for_50_draws_refuses_shares_of_10():
    import pytest
    from final import check_draws
    check_draws([dict(share=.34), dict(share=.1)], dict(samples=50)); check_draws([dict(share=.3)], dict())
    with pytest.raises(SystemExit):
        check_draws([dict(share=.3), dict(share=1.)], dict(samples=50))


def test_flickr_scorer_writes_every_row_once(tmp_path, monkeypatch):
    """The Flickr8k branch of final.py on made-up captions: no real output is read or scored."""
    import json
    import pytest
    import final as F
    rows = [dict(id=f"validation_{k:04d}", draft="a dog sits on a chair", bundle_id="x") for k in range(3)]
    T = [dict(id=r["id"], cls="chair", obj="chair", group="furniture", margin=m, share=s, vqa=.5, learned=m) for r, m, s in zip(rows, (-3., 3., 3.), (.02, .96, 1.))]
    texts = {(r["id"], "chair"): dict(re_look="a dog sits on a bench", re_ctrl="a dog sits", plus_look="a dog sits", plus_ctrl="a dog sits", cut="a dog sits", retell="") for r in rows}
    monkeypatch.setattr(F, "load", lambda splits, metric: (rows, T, texts)); monkeypatch.setattr(F.config, "RESULTS", tmp_path); monkeypatch.setattr(F, "P", tmp_path)
    monkeypatch.setattr(F.V, "lowest", lambda T, n: {}); monkeypatch.setattr(F.sys, "argv", ["final.py", "flickr", "--split", "validation"])
    with pytest.raises(SystemExit, match="retell.py"):
        F.main()
    monkeypatch.setattr(F, "check_told", lambda splits: None); monkeypatch.setattr(F, "HERE", tmp_path); (tmp_path / "out").mkdir(); same = {a: "a dog sits on a chair" for a in ("system", "onepool", "elsewhere", "no_look", "pool", "cut")}; import eye_system as Y; monkeypatch.setattr(Y, "OUT", tmp_path / "out"); monkeypatch.setattr(Y, "P", tmp_path); (tmp_path / "A_validation_lcr4.json").write_text(json.dumps(rows))
    (tmp_path / "out/sys_validation.json").write_text(json.dumps(dict(spelt={}, raw={}, judged={r["id"]: [["dog", .9], ["chair", .2]] for r in rows}, doubted={rows[1]["id"]: dict(word="chair", box=[0, 0, 1, 1], text=dict(same, system="a dog sits on a couch")), rows[2]["id"]: dict(word="chair", box=None, text=same)}, rand={rows[0]["id"]: dict(text=dict(system="a cat sits on a chair"))})))
    (tmp_path / "out/tell_validation.json").write_text(json.dumps({rows[1]["id"]: dict(chosen="bench", kin=["bench"], ok=False, ok_top=False, texts=dict(bench="a dog sits on a bench"))})); (tmp_path / "out/verb_validation.json").write_text("{}")
    F.main()
    out = json.loads((tmp_path / "lcr_final_flickr_validation.json").read_text()); caps = json.loads((tmp_path / "lcr_final_flickr_validation_captions.json").read_text())
    assert out["systems"]["LCR-clean"]["changed"] == 1 and caps["LCR-clean"]["validation_0000"] == "a dog sits on a bench" and caps["LCR-clean"]["validation_0001"] == rows[1]["draft"]
    assert out["systems"]["LCR-2"]["changed"] == 1 and caps["LCR-2"]["validation_0001"] == "a dog sits on a couch" and caps["LCR-2"]["validation_0002"] == rows[2]["draft"] and out["systems"]["LCR-2@rand"]["changed"] == 1 and out["systems"]["LCR-2@cut"]["changed"] == 0
    assert {"draft", "LCR", "LCR-clean", "LCR-clean@cem", "LCR-stack", "LCR-stack@ctrl", "LCR-stack@noretell", "LCR-stack@rand", "LCR-stack@likely", "LCR-stack@tlc"} <= set(out["systems"])
    with pytest.raises(SystemExit):
        F.main()
