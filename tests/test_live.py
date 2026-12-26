"""lcr/live.py and scripts/54_demo.py with fakes: no BLIP, OWLv2 or SAM is loaded."""
import copy
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from lcr import cache, config, data, live, pipeline
from lcr import region_evidence as re
from lcr.vocab import CLASS_INDEX, CLASSES

ROOT = Path(__file__).resolve().parent.parent
WORDS = "a the dog man ball frisbee cat chases on grass runs tree with".split()
TRUST = dict(mu=[0, 0, 0, 0], sd=[1, 1, 1, 1], w=[0, 1, 0, 0, 0])       # P(supported) = sigmoid(detector margin)
NULL = np.zeros((577, 768), np.float32)


class Tok:
    vocab = {w: i + 3 for i, w in enumerate(WORDS)}

    def get_vocab(self):
        return self.vocab

    def __call__(self, text, add_special_tokens=True):
        return dict(input_ids=[self.vocab.get(w, 0) for w in text.split()])


class FakeCap:
    """Word-level captioner. `draft` is what it drafts, `proposal` what it writes when it is guided."""
    dev, bos, sep, pad = torch.device("cpu"), 1, 2, 0

    def __init__(self, draft, proposal=""):
        self.tok, self.draft, self.proposal, self.seen, self.guided = Tok(), draft, proposal, [], 0
        self.model = SimpleNamespace(text_decoder=SimpleNamespace(generate=self._guided))
        self.names = {v: k for k, v in Tok.vocab.items()}

    def _ids(self, text):
        return torch.tensor([[self.bos, *self.tok(text)["input_ids"], self.sep]])

    def _guided(self, **kw):
        self.guided += 1
        return self._ids(self.proposal)

    def generate(self, emb):
        self.seen.append(emb.clone())
        return self._ids(self.draft)

    def decode(self, ids):
        return [" ".join(self.names[i] for i in r if i in self.names) for r in ids.tolist()]

    def encode_captions(self, captions):
        ids = self._ids(captions[0])
        return ids, torch.ones_like(ids)

    def word_alignment(self, row):
        at = [(self.names[i], p) for p, i in enumerate(row.tolist()) if i in self.names]
        return [w for w, _ in at], [p for _, p in at]

    def decoder_forward(self, ids, mask, emb):
        g = torch.Generator().manual_seed(0)
        logits = torch.randn(1, ids.shape[1], 40, generator=g) * (1 + emb.float().mean())
        return SimpleNamespace(logits=logits)

    def cross_attention(self, emb, ids):
        a = torch.full((1, 12, 12, ids.shape[1], 577), 1e-4)
        for t in range(ids.shape[1]):                  # step t predicts token t+1; each word looks at its own column
            a[0, :, :, t, 1 + 24 * 12 + (3 * t) % 24] += 1
        return a, self.decoder_forward(ids, None, emb).logits


@pytest.fixture
def world(monkeypatch):
    """Real S4 bundle and thresholds, one-hot class queries, and a detector that sees a dog and a frisbee."""
    bundle = json.loads(re.CHECK4_BUNDLE_PATH.read_text())
    q = np.eye(len(CLASSES), 512, dtype=np.float32)
    bundle["query_sha256"] = hashlib.sha256(q.tobytes()).hexdigest()
    bundle["id"] = re.fingerprint(bundle)
    checker = re.RegionChecker(bundle, q)
    monkeypatch.setattr(re.RegionChecker, "load", classmethod(lambda cls, path=None: checker))
    monkeypatch.setattr(pipeline, "class_queries", lambda: q)
    monkeypatch.setattr(data, "_frame", lambda split: pytest.fail(f"the live path opened the dataset ({split})"))
    embeds = np.full((2, 512), -12, np.float16)
    embeds[:, CLASS_INDEX["dog"]] = embeds[:, CLASS_INDEX["frisbee"]] = 6
    prop = dict(boxes=np.array([[0, .2, 1, .9], [.1, .4, .9, .7]], np.float16), objectness=np.array([.9, .8], np.float16),
                embeds=embeds, shift=np.zeros(2, np.float16), scale=np.ones(2, np.float16))
    patches = np.random.default_rng(0).normal(size=(577, 768)).astype(np.float16)
    img = live.LiveImage("x.jpg", Image.new("RGB", (60, 40), "white"), "s", patches, prop)
    return SimpleNamespace(image=img, trust=dict(TRUST, bundle_id=bundle["id"]), sam=None)


def run(w, cap, iid="live_0000", **kw):
    with live.mount([w.image]):
        return live.run_image(cap, iid, null=NULL, trust_model=w.trust, sam=w.sam, **kw)


def test_contradicted_word_is_replaced_and_accepted(world):
    steps = []
    t = run(world, FakeCap("a dog chases a ball", "a dog chases a frisbee"), step=lambda n, _: steps.append(n))
    assert [(c["word"], c["action"]) for c in t["claims"]] == [("dog", "keep"), ("ball", "replace")]
    assert t["claims"][1]["substitute"] == "frisbee" and t["claims"][1]["margin"] < 0 < t["claims"][0]["margin"]
    for n in ("LCR-G", "LCR-A"):
        assert (t["systems"][n]["status"], t["systems"][n]["final"]) == ("changed", "a dog chases a frisbee")
    s = t["systems"]["LCR-S"]                                         # the verb needs its object: no safe cut
    assert (s["status"], s["final"], s["flagged"]) == ("no_safe_cut", t["draft"], ["ball"])
    assert steps == ["draft", "look", "check", "LCR-G", "LCR-A", "LCR-S"]
    json.dumps(t)


def test_subtraction_takes_the_phrase_out_and_writes_nothing(world, monkeypatch):
    monkeypatch.setattr(live.subtract, "fluency", lambda cap, emb, texts: np.zeros(len(texts)))
    t = run(world, FakeCap("a dog with a ball runs on the grass", "a dog runs"))
    s = t["systems"]["LCR-S"]
    assert (s["status"], s["final"], s["flagged"]) == ("changed", "a dog runs on the grass", ["ball"])


def test_unsupported_proposal_is_rejected_and_the_draft_stays(world):
    t = run(world, FakeCap("a dog chases a ball", "a dog chases a cat"))
    s = t["systems"]["LCR-G"]
    assert s["status"] == "rejected" and s["final"] == t["draft"] and s["proposal"] == "a dog chases a cat"
    assert [c["action"] for c in s["recheck"]] == ["keep", "remove"] or s["recheck"][1]["action"] == "replace"


def test_nothing_contradicted_never_calls_the_generator(world):
    cap = FakeCap("a dog runs")
    t = run(world, cap)
    assert cap.guided == 0 and {s["status"] for s in t["systems"].values()} == {"no_contradiction"}
    t = run(world, FakeCap("the runs"))
    assert t["claims"] == [] and t["systems"]["LCR-A"]["final"] == "the runs"


def test_arbiter_can_hold_back_what_check_wants(world):
    world.trust["w"] = [50, 0, 0, 0, 0]                                # always "supported"
    t = run(world, FakeCap("a dog chases a ball", "a dog chases a frisbee"))
    assert t["systems"]["LCR-G"]["status"] == "changed" and t["systems"]["LCR-A"]["status"] == "no_contradiction"
    assert t["claims"][1]["arbitrated"] == "keep_elsewhere" and t["claims"][1]["action"] == "replace"


def test_memory_and_disk_paths_give_the_same_trace(world, monkeypatch):
    """The same features read as train_0007 from the split caches and as live_0000 from memory."""
    blip = {7: world.image.patches}
    monkeypatch.setattr(cache, "open_blip", lambda split, mode="r": blip)
    monkeypatch.setattr(cache, "OwlCache", lambda split: {7: world.image.prop})
    monkeypatch.setattr(data, "load_image", lambda iid: world.image.image)
    caps = [FakeCap("a man with a ball", "a man with a frisbee") for _ in range(2)]
    world.sam = lambda image, maps: np.tile(np.array([.1, .1, .5, .9], np.float32), (len(maps), 3, 1))
    disk, mem = (run(world, c, i) for c, i in zip(caps, ("train_0007", "live_0000")))
    assert torch.equal(caps[0].seen[0], caps[1].seen[0])
    assert disk.pop("id") != mem.pop("id") and disk == mem
    assert mem["claims"][0]["box_source"] == "sam"


def test_mount_serves_only_live_and_restores_even_after_an_error(world):
    before = cache.open_blip, cache.OwlCache, data.load_image
    with pytest.raises(RuntimeError):
        with live.mount([world.image]) as ids:
            assert ids == ["live_0000"] and data.load_image(ids[0]) is world.image.image
            assert cache.open_blip("live")[0] is world.image.patches
            raise RuntimeError
    assert before == (cache.open_blip, cache.OwlCache, data.load_image)


def test_a_different_check_bundle_is_refused(world):
    world.trust["bundle_id"] = "other"
    with pytest.raises(ValueError, match="bundle"):
        run(world, FakeCap("a dog runs"))


def test_trained_pathway_uses_the_evaluation_code_and_leaves_no_evidence_behind(world):
    log = []
    pathway = SimpleNamespace(set_evidence=lambda ev: log.append(ev))
    trainer = dict(Bank=lambda rows, q: rows, evaluate=lambda cap, p, bank, ids, mode, th, refs, condition: (
        {ids[0]: "a dog chases a cat"}, log.append((mode, condition, refs))))
    t = run(world, FakeCap("a dog chases a ball", "a dog chases a frisbee"),
            trained=live.Trained("ours_x_lcr4", pathway, trainer, None))
    s = t["systems"]["ours_x_lcr4"]
    assert log == [("ours", "real", {}), None]
    assert s["final"] == "a dog chases a cat" and s["recheck_clean"] is False      # shown, but not overruled


def test_signals_match_their_definition(world):
    cap = FakeCap("a dog runs")
    emb = torch.ones(577, 768)
    s = live.caption_signals(cap, emb, torch.zeros(577, 768), dict(draft="a dog runs", claims=[dict(cls="dog", pos=2)]))["dog"]
    ids, _ = cap.encode_captions(["a dog runs"])
    p, p0 = (torch.softmax(cap.decoder_forward(ids, None, e).logits[0, 1], -1).numpy() for e in (emb, 0 * emb))
    k = Tok.vocab["dog"]
    assert np.isclose(s["lp"], np.log(p[k]), atol=1e-5) and np.isclose(s["vis_gain"], np.log(p[k] / p0[k]), atol=1e-5)
    assert np.isclose(s["entropy"], -(p * np.log(p)).sum(), atol=1e-5) and s["rel_pos"] == 2 / 4
    with pytest.raises(ValueError, match="alignment"):
        live.caption_signals(cap, emb, emb, dict(draft="a dog runs", claims=[dict(cls="dog", pos=1)]))


def test_average_image_is_half_b_and_computed_once(tmp_path, monkeypatch):
    mm = np.arange(5 * 2 * 3, dtype=np.float16).reshape(5, 2, 3)
    monkeypatch.setattr(cache, "open_blip", lambda split: mm)
    monkeypatch.setattr(data, "ids", lambda split: ["train_0003", "train_0001"])
    path = tmp_path / "mean.npy"
    assert np.array_equal(live.average_image(path), mm[[1, 3]].mean(0))
    monkeypatch.setattr(cache, "open_blip", lambda split: pytest.fail("computed twice"))
    live.average_image(path)


def test_live_image_applies_orientation_and_cache_precision():
    im = Image.new("RGB", (30, 20)); exif = im.getexif(); exif[0x0112] = 6
    buf = io.BytesIO(); im.save(buf, "JPEG", exif=exif)
    x = live.LiveImage.from_bytes(buf.getvalue(), "phone.jpg")
    assert x.image.size == (20, 30) and x.sha256 == hashlib.sha256(buf.getvalue()).hexdigest()
    x.encode(SimpleNamespace(encode_images=lambda ims: torch.ones(1, 577, 768) / 3))
    assert x.patches.shape == (577, 768) and x.patches.dtype == np.float16


def test_compare_reports_decisions_scores_and_outputs(world):
    t = run(world, FakeCap("a dog chases a ball", "a dog chases a frisbee"))
    same = lambda b, **k: live.compare(t, b, **{**dict(score_tol=1e-5, min_iou=.999), **k})
    assert same(copy.deepcopy(t))["ok"]
    b = copy.deepcopy(t); b["claims"][1]["action"] = "remove"
    assert "action" in same(b)["differences"][0]
    b = copy.deepcopy(t); b["claims"][0]["s_claim"] += .05
    assert not same(b)["ok"] and same(b, score_tol=.1)["ok"]
    b = copy.deepcopy(t); b["claims"][0]["box"] = [0, 0, .1, .1]
    assert not same(b, min_iou=.9)["ok"]
    b = copy.deepcopy(t); b["systems"]["LCR-A"]["final"] = "a dog"
    assert "LCR-A" in same(b)["differences"][0]


def test_word_changes_and_outcomes():
    a, b = live.word_changes("a dog chases a ball.", "a dog chases an old frisbee")
    assert [w for w, ch in a if ch] == ["a", "ball."] and [w for w, ch in b if ch] == ["an", "old", "frisbee"]
    assert not any(ch for side in live.word_changes("a dog.", "a dog") for _, ch in side)
    row = dict(draft="a dog on a bench", claims=[dict(cls=c, kind="thing") for c in ("dog", "bench")])
    got = [live.outcome(row, text, {"dog"}) for text in
           ("a dog on a bench.", "a dog on the grass", "a bench", "a cat", "a dog near a bench")]
    assert got == ["unchanged", "repair", "loss", "mixed", "neutral"]


@pytest.fixture(scope="module")
def demo():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("s54", ROOT / "scripts" / "54_demo.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("draft,proposal,says", [
    ("a dog chases a ball", "a dog chases a frisbee", "caption changed and accepted"),
    ("a dog chases a ball", "a dog chases a cat", "rejected by the re-check"),
    ("a dog runs", "", "nothing to correct"), ("the runs", "", "nothing to check")])
def test_terminal_trace_and_figure(world, demo, tmp_path, capsys, draft, proposal, says):
    t = run(world, FakeCap(draft, proposal), step=demo.Printer())
    out = capsys.readouterr().out
    assert says in out and "Look" in out and "LCR-A" in out
    demo.draw(json.loads(json.dumps(t)), world.image.image, tmp_path / "a.b")
    assert Image.open(tmp_path / "a.b.png").size == (1920, 1080) and (tmp_path / "a.b.pdf").exists()


@pytest.fixture
def commands(world, demo, tmp_path, monkeypatch):
    """The command line with the model loaders replaced; everything after them is the real code."""
    monkeypatch.setattr(demo, "TRUST", tmp_path / "trust.json")
    cache.save_json(world.trust, demo.TRUST)
    monkeypatch.setattr(live, "average_image", lambda: NULL)
    monkeypatch.setattr(live, "LazySam", lambda dev: None)
    monkeypatch.setattr(demo, "detect", lambda images: [setattr(x, "prop", world.image.prop) for x in images])
    cap = FakeCap("a dog chases a ball", "a dog chases a frisbee")
    cap.encode_images = lambda ims: torch.from_numpy(world.image.patches)[None]
    monkeypatch.setattr(demo, "captioner", lambda: cap)
    photo = tmp_path / "photo.jpg"; world.image.image.save(photo)
    return SimpleNamespace(photo=photo, out=tmp_path / "out", cap=cap)


def test_run_and_render_commands(commands, demo):
    demo.main(["run", str(commands.photo), str(commands.photo), "--out", str(commands.out)])
    assert {f.name for f in commands.out.iterdir()} == {".gitignore", *(f"photo{s}.{e}" for s in ("", "_1") for e in ("png", "pdf", "json"))}
    t = cache.load_json(commands.out / "photo.json")
    assert t["systems"]["LCR-A"]["final"] == "a dog chases a frisbee" and t["name"] == "photo.jpg"
    (commands.out / "photo.png").unlink()
    demo.main(["render", str(commands.out / "photo.json"), str(commands.photo), "--out", str(commands.out)])
    assert (commands.out / "photo.png").exists()


@pytest.mark.parametrize("live_feature_error,code", [(0, 0), (9, 1)])
def test_verify_command_passes_on_equal_paths_and_fails_on_a_changed_detector(
        commands, demo, world, tmp_path, monkeypatch, live_feature_error, code):
    iid = next(f"train_{i:04d}" for i in range(99) if re.partition(f"train_{i:04d}") == "cal")
    k = data.parse_id(iid)[1]
    monkeypatch.setattr(cache, "open_blip", lambda split, mode="r": {k: world.image.patches})
    monkeypatch.setattr(cache, "OwlCache", lambda split: {k: world.image.prop})
    monkeypatch.setattr(data, "load_image", lambda i: world.image.image)
    monkeypatch.setattr(demo, "export", lambda i, folder: commands.photo)
    monkeypatch.setattr(demo, "P", tmp_path)
    row, _ = next(pipeline.run(commands.cap, [iid], bs=1, region_rule="lcr"))
    emb = torch.from_numpy(world.image.patches).float()
    cache.save_json([row], tmp_path / "A_B_lcr4.json")
    cache.save_json({iid: live.caption_signals(commands.cap, emb, torch.from_numpy(NULL), row)}, tmp_path / "A_B_look4_capsig.json")
    cache.save_json(dict(captions={iid: "a dog chases a frisbee"}), tmp_path / "retell_eval_B_cal_LCR-G.json")
    if live_feature_error:
        bad = dict(world.image.prop, shift=world.image.prop["shift"] + live_feature_error)
        monkeypatch.setattr(demo, "detect", lambda images: [setattr(x, "prop", bad) for x in images])
    with pytest.raises(SystemExit) as e:
        demo.main(["verify", "--n", "1", "--out", str(commands.out)])
    report = cache.load_json(commands.out / "verify.json")
    assert e.value.code == code and report["ok"] is (code == 0)
    assert report["images"][0]["memory"]["ok"] and report["saved_retell_outputs_compared"] == ["LCR-G"]
