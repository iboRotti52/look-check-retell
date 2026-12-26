"""rt.py without a GPU or real weights: a tiny random BLIP (48 numbers wide, 12 x 12 heads) and stored records. pytest, CPU."""
import os
from pathlib import Path

os.environ.setdefault("LCR_DEVICE", "cpu")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import sys  # noqa: E402
sys.path[:0] = [str(Path(__file__).parent)]
import rt  # noqa: E402
from lcr import cache, coco, config  # noqa: E402


@pytest.fixture(scope="module")
def X():
    from transformers import BlipConfig, BlipForConditionalGeneration, BlipProcessor
    from lcr.captioner import Captioner
    torch.manual_seed(0); coco.register(); real = BlipConfig.from_pretrained(config.BLIP_NAME); t = real.text_config.to_dict() | dict(hidden_size=48, encoder_hidden_size=48, intermediate_size=96, projection_dim=48); v = real.vision_config.to_dict() | dict(hidden_size=48, intermediate_size=96, num_hidden_layers=1, num_attention_heads=4, projection_dim=48); m = BlipForConditionalGeneration(BlipConfig(text_config=t, vision_config=v, projection_dim=48)).eval().requires_grad_(False)
    cap = Captioner.__new__(Captioner); cap.dev, cap.processor, cap.model = torch.device("cpu"), BlipProcessor.from_pretrained(config.BLIP_NAME), m; cap.tok = cap.processor.tokenizer; tc = m.config.text_config; cap.bos, cap.sep, cap.pad = tc.bos_token_id, tc.sep_token_id, tc.pad_token_id; return rt.context(cap)


SEEN, NAMES = rt.eye("cocodev0")
DRAFT, TARGET = "a man is riding a skateboard down the street", "a man is riding a bicycle down the street"


def seen(**p):
    return {n: p.get(n.replace(" ", "_"), -6.) for n in NAMES}


def place_of(X, i="x", target=TARGET):
    full = torch.randn(1, 577, 48); prop = dict(boxes=np.array([[.1, .1, .6, .7]], np.float32), objectness=np.ones(1, np.float32)); w = rt.place(X, full, prop, DRAFT, "skateboard"); assert w is not None
    return dict(id=i, source="beam", draft=DRAFT, word="skateboard", pre=w[0], map=np.asarray(w[1], np.float32), box=w[2], ids=rt.tokens(X.cap, w[0]), target=target, crop=torch.randn(577, 48).half(), held=False), full


def bare(X):
    lay = X.cap.model.text_decoder.bert.encoder.layer
    for k in range(len(lay)):
        while hasattr(lay[k], "base"):
            lay[k] = lay[k].base


def test_records_turn_only_the_word(X):
    s = seen(person=5., skateboard=3., bicycle=4.); r = rt.record(X, s, DRAFT); assert [(x[0], x[5]) for x in r] == [("person", rt.KEEP), ("skateboard", rt.KEEP)]
    d = rt.turn(X, s, DRAFT, r, "skateboard", rt.REMOVE); assert d[0] == r[0] and d[1][5] in (rt.REMOVE, rt.REPLACE) and d[1][2] < .5; assert rt.turn(X, s, DRAFT, d, "skateboard", rt.KEEP)[1][2] > .5


def test_place_is_locked_before_the_word(X):
    q, _ = place_of(X); assert q["pre"] and "skateboard" not in q["pre"] and DRAFT.startswith(" ".join(q["pre"]))


def test_second_check(X):
    s = seen(person=5., bicycle=4.); assert rt.passes(X, s, DRAFT, "skateboard", TARGET + "."); assert not rt.passes(X, s, DRAFT, "skateboard", DRAFT); assert not rt.passes(X, s, DRAFT, "skateboard", "a man is riding a horse down the street"); assert not rt.passes(X, s, DRAFT, "skateboard", "a man is riding a bicycl down the street")
    assert rt.best(X, s, DRAFT, "skateboard", ["a street with a tree on it", TARGET], {"a street with a tree on it": 0., TARGET: -3.}) == TARGET


def test_answers_line_up(X):
    q, _ = place_of(X, "i"); a = rt.answers(X, {"i": seen(person=5., skateboard=3., bicycle=4.)}, [q]); assert len(a) == 1; a = a[0]; tok = X.cap.tok.convert_ids_to_tokens
    assert tok(a["a"])[a["at"]].startswith("skate") and a["cut"] >= len(q["ids"]) and a["a"][:a["cut"]] == a["b"][:a["cut"]] and a["a"][a["cut"]] != a["b"][a["cut"]]
    assert not rt.answers(X, {"i": seen(person=5.)}, [dict(q, target=q["draft"])])


def test_starts_as_the_frozen_captioner_and_learns_to_obey(X):
    model = rt.Two(X.cap, NAMES); q, full = place_of(X, "i"); Q = rt.answers(X, {"i": seen(person=5., skateboard=3., bicycle=4.)}, [q] * 4); emb = torch.cat([full, q["crop"][None].float()], 1).expand(4, -1, -1)
    ids = torch.tensor([Q[0]["a"]]); model.path.set_evidence(None); a = X.cap.decoder_forward(ids, torch.ones_like(ids), emb[:1]).logits; model.tell(full, [Q[0]["drop"]], [{"skateboard": q["map"]}]); b = X.cap.decoder_forward(ids, torch.ones_like(ids), emb[:1]).logits; assert torch.equal(a, b)
    opt = torch.optim.AdamW(model.path.parameters(), 3e-3); first = None
    for _ in range(60):
        loss, info = rt.loss_of(model, Q, emb); first = first or (loss.item(), info); opt.zero_grad(); loss.backward(); opt.step()
    print(first, loss.item(), info); assert abs(first[1]["gap"]) < 1e-4 and info["gap"] > 1. and info["ce"] < first[1]["ce"]; model.path.uninstall(X.cap.model.text_decoder); model.path.set_evidence(None)


def test_write_and_train_run_end_to_end(X, tmp_path, monkeypatch):
    """The real files of cocodev0 through train() and write() with the tiny captioner."""
    from PIL import Image
    monkeypatch.setattr(rt, "context", lambda cap=None: X); monkeypatch.setattr(rt, "D", tmp_path); monkeypatch.setattr(rt, "OUT", tmp_path / "out"); monkeypatch.setattr(rt, "CKPT", tmp_path / "ck.pt"); monkeypatch.setattr(rt, "HERE", tmp_path); monkeypatch.setattr(rt, "SAMPLES", 3); monkeypatch.setattr(rt, "eye", lambda s: (SEEN if s == "cocodev0" else {"train_0004": seen(person=5., skateboard=3., bicycle=4.)}, NAMES)); monkeypatch.setattr(rt.cache, "open_blip", lambda s: np.random.default_rng(0).normal(size=(5, 577, 48)).astype(np.float16)); monkeypatch.setattr(rt.data, "load_image", lambda i: Image.fromarray(np.random.default_rng(1).integers(0, 255, (300, 400, 3), np.uint8)))
    q, _ = place_of(X, "train_0004"); torch.save([q] * 8 + [dict(q, held=True)] * 3, tmp_path / "rt2_places.pt"); rt.train(3, 4, 1e-3, 1, 5); r = cache.load_json(tmp_path / "two_report.json"); assert r["steps_done"] == 3 and set(r["after"]) == {"keep", "drop", "none", "frozen"}
    bare(X)
    rt.write(["cocodev0"], limit=4); o = cache.load_json(tmp_path / "out/two_cocodev0.json"); assert o and all({"frozen", "trained", "none", "turned", "elsewhere", "trained_many", "frozen_many"} <= set(v["text"]) for v in o.values())


def test_places_runs(X, tmp_path, monkeypatch):
    from PIL import Image
    monkeypatch.setattr(rt, "context", lambda cap=None: X); monkeypatch.setattr(rt, "D", tmp_path); monkeypatch.setattr(rt, "SAMPLES", 2); n = 6000; monkeypatch.setattr(rt.cache, "open_blip", lambda s: {k: np.random.default_rng(k).normal(size=(577, 48)).astype(np.float16) for k in range(n)}); monkeypatch.setattr(rt.data, "load_image", lambda i: Image.new("RGB", (400, 300))); monkeypatch.setattr(rt.data, "references", lambda i: []); monkeypatch.setattr(rt.cache, "OwlCache", lambda s: {k: dict(boxes=np.array([[.1, .1, .6, .7]], np.float32), objectness=np.ones(1, np.float32)) for k in range(n)})
    monkeypatch.setattr(rt, "eye", lambda s: ({r["id"]: seen(person=5., dog=5., bicycle=3.) for r in cache.load_json(config.CACHE / "pipeline/A_B_lcr4.json")[:32]}, NAMES)); monkeypatch.setattr(rt, "passes", lambda X, s, d, w, t: bool(t)); monkeypatch.setattr(rt, "sample", lambda cap, emb, pre, n=2: [["a man is standing in the grass"] * n for _ in pre]); rt.places(32); q = torch.load(tmp_path / "rt2_places.pt", weights_only=False); assert len(q) > 5 and {"crop", "ids", "target", "held", "map"} <= set(q[0])


def test_cemplus_runs_on_words_inside_and_outside_its_list(X, tmp_path, monkeypatch):
    from PIL import Image
    from lcr import check
    class Det:
        def proposals(self, ims): return [dict(boxes=np.array([[0, 0, .5, .5], [.2, .2, .9, .9]], np.float32), objectness=np.ones(2, np.float32), embeds=np.random.default_rng(0).normal(size=(2, 512)).astype(np.float32), shift=np.zeros(2, np.float32), scale=np.ones(2, np.float32))]
    monkeypatch.setattr(rt, "context", lambda cap=None: X); monkeypatch.setattr(rt, "OUT", tmp_path); monkeypatch.setattr(check, "Detector", Det); monkeypatch.setattr(rt.torch, "load", lambda *a, **k: {}); monkeypatch.setattr(rt.retell, "load_pathway_state", lambda p, s: p); monkeypatch.setattr(rt.data, "load_image", lambda i: Image.new("RGB", (400, 300)))
    bare(X); rt.cemplus(["cocodev1-git"], limit=12); o = cache.load_json(tmp_path / "cemplus_cocodev1-git.json"); assert len(o) > 8 and {v["own_record"] for v in o.values()} == {True, False}
