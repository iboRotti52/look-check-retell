import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import embr  # noqa: E402
from collections import Counter  # noqa: E402
from edits import drop_all, drop_phrase  # noqa: E402


def test_phrase_spans():
    assert drop_phrase("a man in a red shirt and jeans is running", "shirt") == "a man in jeans is running"
    assert drop_phrase("a woman in a green jacket is walking down a dirt path.", "jacket") == "a woman is walking down a dirt path"
    assert drop_phrase("a dog is running on the grass", "dog") is None                     # subjects are never cut
    assert drop_all("a dog is running on the grass", ["dog"]) is None


def test_consensus_leaves_itself_out_and_prefers_the_majority():
    s = ["a dog runs on grass", "a dog runs on the grass", "a cat sleeps on a bed"]
    c = embr.consensus(embr.similarity(s, s, Counter(), 5.), s, s)
    assert c[1] > c[2] and c.max() < 1
    assert np.allclose(np.diag(embr.similarity(s, s, Counter(), 5.)), 1)


def test_half_A_ids_match_the_project_split(monkeypatch):
    monkeypatch.setattr(embr.data, "num_images", lambda s: 6000)
    assert embr.data_ids_A() == embr.data.ids("A")


def tiny_captioner():
    """Random two-layer BLIP decoder with the real generate() path; no download."""
    from transformers import BertTokenizerFast
    from transformers.models.blip.configuration_blip import BlipTextConfig
    from transformers.models.blip.modeling_blip_text import BlipTextLMHeadModel
    from lcr.captioner import Captioner
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[DEC]", *"a dog man runs in on the red shirt grass ball with".split()]
    cfg = BlipTextConfig(vocab_size=len(words), hidden_size=16, encoder_hidden_size=768, intermediate_size=16, num_hidden_layers=2,
                         num_attention_heads=2, max_position_embeddings=64, bos_token_id=5, sep_token_id=3, pad_token_id=0, is_decoder=True)
    cap = Captioner.__new__(Captioner)
    cap.dev = torch.device("cpu"); cap.tok = BertTokenizerFast(vocab={w: k for k, w in enumerate(words)})
    cap.model = SimpleNamespace(text_decoder=BlipTextLMHeadModel(cfg).eval()); cap.bos, cap.sep, cap.pad = 5, 3, 0
    return cap


def test_gpu_stages_run_end_to_end_on_a_tiny_decoder(monkeypatch, tmp_path):
    cap = tiny_captioner(); rng = np.random.default_rng(0)
    rows = [dict(id=f"train_{k:04d}", draft="a man in a red shirt runs on the grass", claims=[]) for k in range(6)]
    monkeypatch.setattr(embr, "OUT", tmp_path); monkeypatch.setattr(embr, "captioner", lambda: cap)
    monkeypatch.setattr(embr, "records", lambda limit=0: rows)
    monkeypatch.setattr(embr.cache, "open_blip", lambda s: rng.normal(size=(6, 577, 768)).astype(np.float16))
    a = SimpleNamespace(limit=0, bs=4, tag="", cached=False)
    embr.generate(a)
    d = embr.cache.load_json(tmp_path / "samples.json")
    assert len(d) == 6 and all(len(v["samples"]) == embr.N_SAMPLES and len(v["beams"]) == embr.N_BEAMS for v in d.values())
    assert len(set(d["train_0000"]["samples"])) > 1
    monkeypatch.setattr(embr, "beliefs", lambda a: (rows, None, lambda n, c: .1 if c == "shirt" and n < 2 else .9))
    embr.regenerate(a)
    g = embr.cache.load_json(tmp_path / "regen.json")
    assert sorted(g) == ["train_0000", "train_0001"] and all("shirt" not in t.split() for v in g.values() for t in v)
