"""CPU tests; the decoder is a tiny randomly initialised one, only BLIP's tokenizer files are read."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import editing as E  # noqa: E402
import train_editor as T  # noqa: E402
from lcr import config  # noqa: E402
from lcr.captioner import Captioner  # noqa: E402


@pytest.fixture
def cap():
    from transformers import BlipProcessor
    from transformers.models.blip.configuration_blip import BlipTextConfig
    from transformers.models.blip.modeling_blip_text import BlipTextLMHeadModel
    torch.manual_seed(0)
    c = object.__new__(Captioner)
    c.dev, c.processor = torch.device("cpu"), BlipProcessor.from_pretrained(config.BLIP_NAME)
    c.tok = c.processor.tokenizer
    cfg = BlipTextConfig(vocab_size=30524, hidden_size=96, encoder_hidden_size=32, intermediate_size=192, num_hidden_layers=2,
                         num_attention_heads=4, max_position_embeddings=128, is_decoder=True)
    c.model = SimpleNamespace(text_decoder=BlipTextLMHeadModel(cfg))
    c.bos, c.sep, c.pad = cfg.bos_token_id, cfg.sep_token_id, cfg.pad_token_id
    return c


def test_tag_and_strip_are_inverse_and_only_touch_the_named_word():
    d = "a dog chases a ball on the grass"
    p = E.tag(d, [("ball", "frisbee"), ("grass", "")])
    assert p == "a dog chases a ball ( no , frisbee ) on the grass ( no )" and T.strip(p) == d and E.tag(d, []) == d


@pytest.mark.parametrize("text,cls,want", [
    ("a man in a red shirt is riding a horse", "shirt", "a man is riding a horse"),
    ("a girl in a cap and goggles sits on the grass", "hat", "a girl in goggles sits on the grass"),
    ("a brown dog is running through the snow with a blue toy in its mouth", "toy", "a brown dog is running through the snow"),
    ("a woman in a black and white checkered shirt is walking down the street", "shirt", "a woman is walking down the street"),
    ("a dog jumps in the air to catch a toy", "toy", "a dog jumps in the air to catch something"),
])
def test_remove_class(text, cls, want):
    assert E.remove_class(text, cls) == want and not E.violations(text, [(cls, "")], want)


def test_violations_name_every_breach():
    d = "a dog chases a ball on the grass"
    assert E.violations(d, [("ball", "frisbee")], "a dog chases a frisbee on the grass") == []
    assert E.violations(d, [("ball", "frisbee")], "a dog chases a ball near a tree") == \
        ["kept ball", "lost grass", "added tree", "missing frisbee"]


def test_weights_mark_the_changed_token_and_the_token_after_a_deletion():
    assert E.edit_weights([1, 2, 3, 9], [1, 7, 3, 9], 5).tolist() == [1, 5, 1, 1]
    assert E.edit_weights([1, 2, 3, 4, 9], [1, 4, 9], 5).tolist() == [1, 5, 1]
    assert E.edit_weights([1, 2], [1, 2], 5).tolist() == [1, 1]


def _sampler(seed=0):
    refs = {"x": ["a dog in a red collar chases a ball on the grass", "a dog runs near a bench"]}
    cl = [dict(cls=c, kind=k, word=c, pos=0, blip_alts=a) for c, k, a in
          (("dog", "thing", ["cat"]), ("bone", "thing", []), ("grass", "stuff", []))]
    rows = [dict(id="x", draft="a dog with a bone is running on the grass", claims=cl)]
    s = E.Sampler(rows, refs, {"ball": ["frisbee"], "dog": ["cat"], "bench": ["chair"], "collar": ["leash"]}, seed)
    assert ("collar", "in a red collar") in s.pool
    s.pool = [("hat", "with a hat")]            # with one image, every harvested phrase names a present class
    return s


def test_sampler_targets_need_the_instruction_and_inserts_restore_the_human_caption():
    s = _sampler()
    ex = [s.draw() for _ in range(400)]
    assert {e[3] for e in ex} == set(E.KINDS)
    for _, p, t, kind in ex:
        assert (p == t) == (kind == "untagged") and ("( no" in p) == (kind not in ("untagged", "ask"))
        if kind == "insert":
            assert t in s.refs["x"] and "hat ( no )" in p
        if kind == "ask":
            assert "( ? )" in p and t in ("right", "wrong")


def test_judge_labels_are_about_the_slot():
    s, lab = _sampler(2), {}
    ex = [s.draw() for _ in range(600)]
    for _, p, t, k in ex:
        if k == "ask":
            lab.setdefault(p.split(" ( ? )")[0].split()[-1], set()).add(t)
    assert lab["bone"] == {"wrong"} and lab["cat"] == {"wrong"} and lab["dog"] == {"right"} and lab["frisbee"] == {"wrong"}


def test_prompt_has_no_loss_and_the_control_has_the_same_targets_and_weights(cap):
    ex = [("x", "a dog chases a ball ( no , frisbee )", "a dog chases a frisbee", "swap"), ("x", "a cat", "a cat", "untagged")]
    ids, mask, w = T.encode(cap, ex, lambda p: p, 5.)
    ids0, mask0, w0 = T.encode(cap, ex, T.strip, 5.)
    for b in range(2):
        assert ids[b][w[b] > 0].tolist() == ids0[b][w0[b] > 0].tolist() and w[b][w[b] > 0].tolist() == w0[b][w0[b] > 0].tolist()
        assert w[b][mask[b] == 0].sum() == 0 and int((ids[b][w[b] == 0] == cap.sep).sum()) == 1
    assert (w[0] == 5).sum() >= 1 and (w[1] == 5).sum() == 0


def test_gradients_reach_every_trainable_and_nothing_frozen(cap):
    dec = cap.model.text_decoder; before = copy.deepcopy(dec.state_dict())
    params = T.unfreeze(dec)
    names = {n for n, _ in params}
    assert names and not any("crossattention" in n or "embeddings" in n for n in names)
    ex = [("x", "a dog chases a ball ( no )", "a dog chases something", "delete")]
    ids, mask, w = T.encode(cap, ex, lambda p: p, 5.)
    emb = torch.randn(1, 5, 32)
    T.token_loss(cap.decoder_forward(ids, mask, emb).logits, ids, w)[0].backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for n, p in params)
    torch.optim.AdamW([p for _, p in params], lr=1e-2).step()
    after = dec.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before if any(f in k for f in T.FROZEN))


def test_tiny_decoder_learns_the_instruction_and_the_control_cannot(cap):
    """Mechanism only (random tiny model, toy captions): with tags the edited word is predictable, without it is not."""
    # the frozen tied embedding is random here; at BERT's 0.02 scale it could not express a confident logit
    torch.nn.init.normal_(cap.model.text_decoder.get_input_embeddings().weight, std=0.3)
    names, rng = ["ball", "frisbee", "stick", "bone"], np.random.default_rng(0)

    def draw():
        a, b = rng.choice(names, 2, replace=False)
        return ("x", f"dog chases {a} ( no , {b} )", f"dog chases {b}", "swap")
    loss, state = {}, copy.deepcopy(cap.model.text_decoder.state_dict())
    for arm, see in (("tagged", lambda p: p), ("control", T.strip)):
        cap.model.text_decoder.load_state_dict(state); rng = np.random.default_rng(0)
        opt, run = torch.optim.AdamW([p for _, p in T.unfreeze(cap.model.text_decoder)], lr=2e-3), []
        for _ in range(150):
            ids, mask, w = T.encode(cap, [draw() for _ in range(16)], see, 5.)
            l, on_edit = T.token_loss(cap.decoder_forward(ids, mask, torch.zeros(16, 3, 32)).logits, ids, w)
            opt.zero_grad(); l.backward(); opt.step(); run.append(float(on_edit))
        loss[arm] = np.mean(run[-20:])
    print(loss)
    assert loss["tagged"] < 0.2 and loss["control"] > 0.4


def test_generation_returns_only_the_new_caption_and_unusable_edits_keep_the_draft(cap):
    cap.model.text_decoder.eval()
    got = T.edit(cap, torch.randn(5, 32), "a dog chases a ball ( no )", beams=2)
    assert len(got) == 2
    d, ed = "a dog jumps in the air to catch a toy", [("toy", "")]
    assert T.contracted(d, ed, ["dog foo bar baz qux air", "a cat", "a dog jumps in"]) == d     # nothing usable: draft
    assert T.contracted(d, ed, ["a cat", "a dog jumps in the air"]) == "a dog jumps in the air"


def test_contract_rejects_glued_phrases():
    d = "a little boy in a blue jacket is holding a soccer ball"
    assert E.violations(d, [("jacket", "")], "a little boy in a blue soccer ball") == ["moved ball"]
    assert E.violations(d, [("jacket", "")], "a little boy is holding a soccer ball") == []


def test_judge_reads_the_answer_step_whatever_the_padding(cap):
    dec = cap.model.text_decoder.eval()
    embs = lambda ix: torch.zeros(len(ix), 3, 32)
    ps = ["a dog ( ? ) runs", "a dog ( ? ) with a big red ball runs on the grass"]
    both = T.judge(cap, embs, ps)
    yes, no = (cap.tok(w, add_special_tokens=False)["input_ids"][0] for w in ("right", "wrong"))
    for p, got in zip(ps, both):
        ids = torch.tensor([[cap.bos, *cap.tok(p, add_special_tokens=False)["input_ids"], cap.sep]])
        lg = cap.decoder_forward(ids, torch.ones_like(ids), torch.zeros(1, 3, 32)).logits[0, -1]
        assert abs(float(lg[yes] - lg[no]) - got) < 1e-4


def _row(i, draft, *cl):
    return dict(id=i, draft=draft, claims=[dict(cls=c, word=c, pos=k, kind="thing", rec_att=dict(action=a, substitute=s, s_image_veto=m, tau_claim=0.))
                                           for k, (c, a, s, m) in enumerate(cl)])


def test_race_uses_the_same_flags_and_twin_images_as_lcr_s():
    from lcr import subtract
    rows = [_row(f"i{k}", "a dog with a stick runs near a bench", ("dog", "keep", "", 3.), ("stick", "remove" if k % 2 else "keep", "", -2. if k % 2 else 2.),
                 ("bench", "keep", "", 2.)) for k in range(12)]
    sig = {r["id"]: {c: dict(lp=-1., vis_gain=1., entropy=1.) for c in ("dog", "stick", "bench")} for r in rows}
    share = {r["id"]: {"dog": 1., "stick": .1, "bench": 1.} for r in rows}
    m = lambda n: dict(mu=[0.] * n, sd=[1.] * n, w=[0., 1.] + [0.] * (n - 1))
    models = dict(arbiter=m(4), belief=m(2), share=m(1))
    seen = []
    execute = lambda r, e: seen.append((r["id"], e)) or E.rule_edit(r["draft"], e)
    out, score = T.systems_for(rows, sig, share, models, execute, lambda asked: [-1. if c["cls"] == "stick" else 1. for _, c in asked], .2)
    changed = {i for i, t in out["E-s4"].items() if "stick" not in t}
    assert changed == {r["id"] for r in rows if subtract.flagged(r, sig[r["id"]], share[r["id"]], models, "S-s4")} == {f"i{k}" for k in range(1, 12, 2)}
    assert out["E-s4"] == out["D-s4"] and out["E-s4+ask"] == out["E-s4"] and len(score) == 36
    rand = {i for i, t in out["E-s4@rand"].items() if "stick" not in t}      # same number, drawn from all eligible claims
    assert len(rand) == len(changed) and subtract.edit.__module__ == "lcr.subtract"


def test_only_development_splits_open():
    for split in ("test", "coco0", "validation"):
        with pytest.raises(ValueError):
            T.inputs(split)


def test_step_check_follows_the_plan():
    assert not T.check_fails(dict(tagged=.5, stripped=2., executed_exactly=80.))
    assert T.check_fails(dict(tagged=1.9, stripped=2., executed_exactly=80.)) and T.check_fails(dict(tagged=.5, stripped=2., executed_exactly=20.))
