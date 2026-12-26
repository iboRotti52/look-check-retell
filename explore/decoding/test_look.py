"""Fakes only: a tiny random BLIP, planted effects, and the pre-registered reading."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import look_analyse as an  # noqa: E402
import look_common as lc  # noqa: E402
import look_probe as pr  # noqa: E402
from lcr.vocab import CLASS_INDEX, CLASSES  # noqa: E402

BOX = [.1, .1, .4, .5]


def claim(cls, pos, box=BOX, action="keep"):
    return dict(cls=cls, kind="thing", word=cls, pos=pos, rec_det=dict(box=[.5, .5, .9, .9]),
                rec_att=dict(action=action, tau_claim=0., s_image_veto=1., regions=[dict(box=box)], region_indices=[0]))


def test_controls_keep_the_size_and_avoid_the_box():
    for box in (BOX, [0, 0, .9, .9], [0, 0, 1, 1]):
        b, o = pr.controls(box, np.random.default_rng(0))
        assert np.allclose(b[:, 2:] - b[:, :2], np.subtract(box[2:], box[:2])) and b.min() >= -1e-9 and b.max() <= 1 + 1e-9
    assert pr.controls(BOX, np.random.default_rng(0))[1].max() <= .1


@pytest.mark.parametrize("how", pr.FILLS)
def test_fill_changes_only_the_box(how):
    img = torch.rand(3, 384, 384); out = pr.fill(img, BOX, how); x0, y0, x1, y1 = pr.pixels(BOX)
    same = torch.ones(384, 384, dtype=torch.bool); same[y0:y1, x0:x1] = False
    assert torch.equal(out[:, same], img[:, same]) and not torch.allclose(out[:, y0:y1, x0:x1], img[:, y0:y1, x0:x1])


def tiny():
    from transformers import BertTokenizerFast
    from transformers.models.blip.configuration_blip import BlipTextConfig
    from transformers.models.blip.modeling_blip_text import BlipTextLMHeadModel
    from lcr.captioner import Captioner
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[DEC]", *"a dog runs with ball on the grass .".split()]
    cfg = BlipTextConfig(vocab_size=len(words), hidden_size=16, encoder_hidden_size=768, intermediate_size=16, num_hidden_layers=2,
                         num_attention_heads=2, max_position_embeddings=64, bos_token_id=5, sep_token_id=3, pad_token_id=0, is_decoder=True)
    torch.manual_seed(0)
    cap = Captioner.__new__(Captioner); cap.dev = torch.device("cpu"); cap.bos, cap.sep, cap.pad = 5, 3, 0
    cap.tok = BertTokenizerFast(vocab={w: k for k, w in enumerate(words)})
    proj = torch.nn.Linear(3, 768)
    vision = lambda pixel_values: (proj(torch.nn.functional.avg_pool2d(pixel_values, 32).flatten(2).transpose(1, 2)),)
    cap.model = SimpleNamespace(text_decoder=BlipTextLMHeadModel(cfg).eval(), vision_model=vision)
    cap.processor = lambda images, return_tensors: dict(pixel_values=torch.stack([torch.from_numpy(np.array(i.resize((384, 384)))).permute(2, 0, 1) / 255. for i in images]))
    return cap


def fake_checker():
    C = len(CLASSES)
    return SimpleNamespace(queries=np.eye(C, 512, dtype=np.float32), M=np.zeros((C, C), bool), bundle=dict(rival_weight=2.))


def test_probe_reads_the_word_with_the_real_decoder():
    cap = tiny(); row = dict(id="cocodev0_0003", draft="a dog runs with a ball", claims=[claim("dog", 2), claim("ball", 6)])
    sig = {c: dict(lp=-1., vis_gain=1., entropy=1.) for c in ("dog", "ball")}
    e = np.zeros((4, 512), np.float32); e[0, CLASS_INDEX["dog"]] = 3; e[2, CLASS_INDEX["dog"]] = 5
    prop = dict(embeds=e, shift=np.zeros(4), scale=np.ones(4))
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (60, 80, 3), np.uint8))
    out = pr.probe_image(cap, row, sig, im, prop, fake_checker(), 5)
    assert set(out) == {"dog", "ball"} and out["dog"]["X"] == 5 and out["dog"]["R_look"] == 3
    px = cap.processor([im], "pt")["pixel_values"]; ids, mask = cap.encode_captions([row["draft"]])
    with torch.no_grad():
        full = torch.log_softmax(cap.decoder_forward(ids, mask, cap.model.vision_model(px)[0]).logits, -1)
    for c, p in (("dog", 2), ("ball", 6)):
        assert abs(out[c]["lp"] - float(full[0, p - 1, ids[0, p]])) < 1e-4
        assert all(set(out[c][f]) == set(pr.BOXES) for f in pr.FILLS) and out[c]["mean"]["look"] != out[c]["lp"]
    f = lc.features(row["claims"][0], sig, {"dog": .5}, out["dog"])
    assert f["gap"] == 2 and abs(f["E_look"] - (out["dog"]["lp"] - out["dog"]["mean"]["look"])) < 1e-9


def planted(n, effect, seed):
    """`effect` separates right from wrong claims only through Look's own box."""
    rng = np.random.default_rng(seed); F, y = [], rng.random(n) < .75
    for t in y:
        f = {k: rng.normal() + .5 * t for k in lc.BASE}
        f.update({k: rng.normal() for k in ("E_ctrl1", "E_ctrl2", "E_det", "E_det_ctrl", "gap", "gap_other", "gap_rand")})
        f["E_look_ctrl"] = (f["E_ctrl1"] + f["E_ctrl2"]) / 2; f["E_look"] = rng.normal() + effect * t
        F.append(f)
    return F, y, np.arange(n) // 2, np.zeros(n), n // 2


@pytest.mark.parametrize("effect,answer", [(1.5, "yes"), (0., "no")])
def test_planted_effect_is_found_and_its_absence_is_a_no(monkeypatch, effect, answer):
    monkeypatch.setattr(an, "B", 200)
    fit, dev = planted(4000, effect, 1), planted(4000, effect, 2)
    t1, m = an.test(fit, dev, "look", "ctrl", ("det",)); t2, _ = an.test(fit, dev, "region", "region_other", ("region_rand",))
    v = an.verdict(t1, t2, True)
    assert v["answer"] == answer and v["attention_specific"] == (answer == "yes") and not v["test2_signal"]
    assert an.verdict(t1, t2, False)["test1_signal"] is False
    t1["n_dev"]["wrong"] = 50
    assert an.verdict(t1, t2, True)["answer"] == "unclear"
    bad = [dict(f, lp=0.) for f in fit[0]]
    with pytest.raises(ValueError):
        an.test((bad, *fit[1:]), dev, "look", "ctrl")


def test_weighted_auroc_matches_the_project_metric():
    from lcr.metrics import auroc
    rng = np.random.default_rng(0); p, y = rng.integers(0, 9, 200) / 9, rng.random(200) < .4; w = rng.integers(0, 3, 200)
    assert abs(an.auroc(p, y, np.ones(200)) - auroc(p[y], p[~y])) < 1e-9
    q, z = np.repeat(p, w), np.repeat(y, w)
    assert abs(an.auroc(p, y, w.astype(float)) - auroc(q[z], q[~z])) < 1e-9


def test_gate_flags_a_word_that_ignores_its_own_box():
    row = dict(claims=[claim("dog", 2), claim("ball", 6)]); sig = {c: dict(lp=-1., vis_gain=1., entropy=1.) for c in ("dog", "ball")}
    p = lambda look: dict(lp=-1., X=1., R_look=1., R_other=None, R_rand=0., mean=dict(look=look, look_c1=-1., look_c2=-1., det=-1., det_c1=-1., det_c2=-1.))
    models = dict(gates={"S-look": dict(features=["E_look"], mu=[1.], sd=[1.], w=[0., 4.])})
    assert [c["cls"] for c in lc.flagged(row, sig, {}, models, "S-look", dict(dog=p(-5.), ball=p(-1.)))] == ["ball"]
    assert lc.flagged(row, sig, {}, models, "S-look") == []
