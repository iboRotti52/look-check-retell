"""Fakes only, CPU: geometry, the identity of doubled tokens, reading the right word, gates, edits and the resume file."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import coco_probe as cp  # noqa: E402
import decide as de  # noqa: E402
import inplace as ip  # noqa: E402
import rewrite as rw  # noqa: E402
import zoom as zo  # noqa: E402

LOOK = [.1, .1, .3, .4]


def tiny():
    from transformers import BertTokenizerFast
    from transformers.models.blip.configuration_blip import BlipTextConfig
    from transformers.models.blip.modeling_blip_text import BlipTextLMHeadModel
    from lcr.captioner import Captioner
    ws = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[DEC]", *dict.fromkeys("a photo of dog runs with ball on the grass . cat frisbee red t - shirt".split())]
    cfg = BlipTextConfig(vocab_size=len(ws), hidden_size=16, encoder_hidden_size=768, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2,
                         max_position_embeddings=64, bos_token_id=5, sep_token_id=3, pad_token_id=0, is_decoder=True)
    torch.manual_seed(0); cap = Captioner.__new__(Captioner); cap.dev = torch.device("cpu"); cap.bos, cap.sep, cap.pad = 5, 3, 0
    cap.tok = BertTokenizerFast(vocab={w: k for k, w in enumerate(ws)}); proj = torch.nn.Linear(3, 768)
    cap.model = SimpleNamespace(text_decoder=BlipTextLMHeadModel(cfg).eval(), vision_model=lambda pixel_values: (proj(torch.nn.functional.avg_pool2d(pixel_values, 64).flatten(2).transpose(1, 2)),))
    cap.processor = lambda images, return_tensors: dict(pixel_values=torch.stack([torch.from_numpy(np.array(i.resize((384, 384)))).permute(2, 0, 1) / 255. for i in images]))
    return cap


def claim(cls, pos, box=LOOK):
    return dict(cls=cls, kind="thing", word=cls, pos=pos, rec_det=dict(box=[.5, .5, .9, .9]), rec_att=dict(action="keep", tau_claim=0., s_image_veto=1., substitute="", regions=[dict(box=box)]))


ROW = dict(id="cocofit0_0003", draft="a dog runs with a ball", bundle_id="b", claims=[claim("dog", 2), claim("ball", 6, [.6, .6, .8, .9])])


def image():
    return Image.fromarray(np.random.default_rng(0).integers(0, 255, (120, 200, 3), np.uint8))


def test_square_stays_inside_and_keeps_the_box():
    for size in ((500, 333), (333, 500)):
        x, y, s = zo.square([.8, .05, .99, .3], size, 1.2)
        assert 0 <= x and x + s <= size[0] + 1e-6 and 0 <= y and y + s <= size[1] + 1e-6 and s >= zo.MIN_PX
    x, y, s = zo.square([0, 0, 1, 1], (500, 333), 1.)
    im = zo.crop(image().resize((500, 333)), (x, y, s)); assert s == 500 and y < 0 and im.size == (500, 500)


def test_elsewhere_has_the_size_and_moves_the_crop_away():
    b, o = zo.elsewhere(LOOK, (500, 400), 1.2, np.random.default_rng(0))
    assert np.allclose(b[2:] - b[:2], [.2, .3]) and o < .05 and b.min() >= 0 and b.max() <= 1


def test_doubling_the_image_tokens_changes_nothing():
    cap = tiny(); e = torch.randn(36, 768); pre = [[5, 6, 9]]
    a, b, c = (zo.next_logprobs(cap, [x], pre)[0] for x in (e, torch.cat([e, e]), torch.cat([e, torch.randn(36, 768)])))
    assert abs(a - b).max() < 1e-5 < abs(a - c).max()


def test_probe_reads_the_word_after_its_own_prefix():
    cap = tiny(); voc = zo.Vocabulary(cap); full = torch.randn(36, 768)
    d = zo.probe(cap, voc, [(ROW, ROW["claims"][1], image(), full)], 1.2, whole=True)[0]
    ids, mask = cap.encode_captions([ROW["draft"]])
    with torch.no_grad():
        lp = torch.log_softmax(cap.decoder_forward(ids, mask, full[None]).logits, -1)[0, 5, ids[0, 6]]
    assert abs(float(d["lp"]["full/draft"][0]) - float(lp)) < 1e-4
    assert {k.split("/")[0] for k in d["lp"]} == {"full", "look", "ctrl", "other", "det", "whole"}


def test_share_ignores_the_words_own_piece():
    v = zo.Vocabulary.__new__(zo.Vocabulary); v.tokens = np.array([3, 7])
    assert np.isclose(v.share(np.log(.2), np.log([.2, .6]), 3), np.log(.25))


def test_rewrite_starts_before_the_noun_phrase():
    assert rw.prefix("a boy is holding a red ball in the park", "ball") == "a boy is holding".split() and rw.prefix("a dog runs", "ball") is None
    cap = tiny(); E = torch.randn(2, 40, 768); both = rw.regenerate(cap, E, [["a", "dog"], ["a", "cat"]])
    assert both == [rw.regenerate(cap, E[k:k + 1], w)[0] for k, w in enumerate((["a", "dog"], ["a", "cat"]))]


def test_run_resumes_from_the_part_file(tmp_path, monkeypatch):
    cap = tiny(); voc = zo.Vocabulary(cap); metric = SimpleNamespace(mentions=lambda t: [t]); full = torch.randn(36, 768); part = tmp_path / "x.part"
    monkeypatch.setattr(cp.data, "load_image", lambda i: image()); monkeypatch.setattr(cp, "SHIFT", np.inf)
    sig = {ROW["id"]: {c: dict(lp=-1., vis_gain=1., entropy=1.) for c in ("dog", "ball")}}
    go = lambda: cp.run(cap, voc, [ROW], sig, metric, lambda i: full, 8, part_file=part)
    a = go(); assert set(a[ROW["id"]]["ball"]["text"]) == {"cut", "re_look", "re_ctrl", "re_det", "in_look", "in_ctrl", "in_det"}
    lines = part.read_text().splitlines(); part.write_text(lines[0] + "\n" + lines[1][:30])          # killed while writing
    b = go(); assert b.keys() == a.keys() and b[ROW["id"]]["ball"]["text"] == a[ROW["id"]]["ball"]["text"] and len(part.read_text().splitlines()) == 2


def planted(n, effect, seed):
    rng = np.random.default_rng(seed); rows, C = [], []
    for i in range(n):
        y = rng.random() < .85; word = "dog" if y else "cat"
        rows.append(dict(id=f"cocofit0_{i:04d}", split="cocofit0", draft=f"a man and a {word} on the grass", truth={"person", "dog"}, bundle="b"))
        f = {k: rng.normal() + 1.0 * y for k in de.BASE} | {k: rng.normal() for k in ("ctrl/joint", "det/joint")}
        f |= {"look/joint": rng.normal() + effect * y, "gone": 0., "area": .1}; f["gone"] = float(rng.random() < .3)
        C.append(dict(img=i, cls=word, group="animal", right=bool(y), f=f, text=dict(cut="a man on the grass", re_look="a man and a dog on the grass", re_ctrl=rows[-1]["draft"], re_det=rows[-1]["draft"],
                                in_look="a man and a dog on the grass", in_ctrl="a man on the grass", in_det="a man on the grass")))
    return rows, C


METRIC = SimpleNamespace(mentions=lambda t: [{"man": "person"}.get(w, w) for w in t.split() if w in ("man", "dog", "cat")])


@pytest.mark.parametrize("effect", [2.5, 0.])
def test_planted_witness_is_found_or_not(monkeypatch, effect):
    monkeypatch.setattr(de, "B", 200); rows, C = planted(1500, effect, 0); keep = de.usable(C)
    r, caps = de.report(rows, C, de.out_of_fold(C, len(rows), keep), keep, METRIC); g = r["witness"]["gain"]
    assert (g["look - base"]["ci95"][0] > 0 and g["look - ctrl"]["ci95"][0] > 0) == (effect > 0)
    assert r["Z-re"]["U"]["value"] > r["Z-cut"]["U"]["value"] and r["Z-re"]["minus_twin"]["ci95"][0] > 0      # naming the dog adds a right object
    assert all(set(caps[s]) and set(caps[s]).isdisjoint(()) for s in de.SYSTEMS)


def test_apply_falls_back_to_the_cut_and_returns_the_exact_draft():
    t = dict(cut="a man on the grass", re_look="a man and a cat on the grass .")
    assert de.apply("A man and a cat on the grass.", "cat", t, "re_look") == "a man on the grass"
    assert de.apply("A man on the grass.", "cat", dict(t, re_look="a man on the grass"), "re_look") == "A man on the grass."


def test_utility_counts_objects():
    rows = [dict(draft="a man and a cat", truth={"person", "dog"})]
    assert de.utility(rows, {0: "a man and a dog"}, METRIC).tolist() == [[1, 0, 0, 1]] and de.U(de.utility(rows, {0: "a cat"}, METRIC))[0] == -100


def test_auroc_ties():
    assert de.auroc(np.array([1., 1., 2.]), np.array([True, False, True]), np.ones(3)) == .75


def test_test_split_is_refused(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["coco_probe.py", "--split", "coco0"])
    with pytest.raises(SystemExit):
        cp.main()


CHAIR = "a woman is sitting on a chair with a baby in her lap."


def fill(draft, cls, beam):
    ws = zo.claims.words(draft); s = ip.slot(ws, cls); w = zo.claims.words(beam); new = ip.filler(ws[:s[0]], w[s[0]:], s[2], ws[s[0]] in ip.PREP)
    return new and ip.join(ws, s, new, cls)


@pytest.mark.parametrize("draft,cls,beam,want", [
    (CHAIR, "chair", "a woman is sitting on the floor while a man watches", "a woman is sitting on the floor with a baby in her lap"),
    ("a woman in a red jacket is sitting in an airplane.", "airplane", "a woman in a red jacket is sitting in front of a group of people", "a woman in a red jacket is sitting in front of a group of people"),
    ("two black cats walking on a path in a park.", "cat", "two black dogs running on a grassy field", "two black dogs walking on a path in a park"),
    ("two black cats walking on a path in a park.", "cat", "two black dog on a field", None),                               # number of the subject
    ("a dog is playing with a toy in the grass.", "toy", "a dog is playing in the grass", None),                             # already named
    (CHAIR, "chair", "a woman is sitting on a wooden chair", None),                                                          # the same claim
    (CHAIR, "chair", "a woman is sitting and smiling", None),                                                                # nothing for the slot
    ("a man is talking on a cellphone.", "phone", "a man is talking on a cell", None)])
def test_only_the_doubted_phrase_changes(draft, cls, beam, want):
    assert fill(draft, cls, beam) == want


def test_no_slot_in_a_compound_or_a_repeated_word():
    assert ip.slot("a boy is playing with a toy gun".split(), "toy") is None and ip.slot("a dog chases a dog".split(), "dog") is None


def test_choose_follows_the_rule():
    cut = "a woman is sitting with a baby in her lap"; floor = "a woman is sitting on the floor with a baby in her lap"
    beams = ["a woman is sitting on the floor", "a woman is sitting on a chair", "a woman is sitting on a couch"]
    score = lambda best: lambda t: np.array([0. if x == best else -.3 for x in t])
    assert ip.choose(CHAIR, "chair", cut, beams, score(floor)) == floor and ip.choose(CHAIR, "chair", cut, beams, score(cut)) == cut
    assert ip.choose(CHAIR, "chair", cut, beams[1:], score(floor)) == cut                                                    # the word has won
    assert ip.choose(CHAIR, "chair", cut, beams, lambda t: np.array([0. if x in (cut, "a woman is sitting on a chair with a baby in her lap") else -.6 for x in t])) == cut
    assert zo.claims.words(ip.choose(CHAIR, "chair", CHAIR, [], None)) == zo.claims.words(CHAIR)


def test_controls_never_reach_script_58():
    assert set(de.MAIN).isdisjoint(de.CONTROLS) and all(("ctrl" in s or "det" in s) == s.startswith(de.CONTROLS) for s in de.SYSTEMS)
