"""The seeing Check on a tiny random encoder: the whole train / stop / resume / apply path, and that only the updates and the head learn."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tagger as M  # noqa: E402


def tiny():
    from transformers import SiglipVisionConfig, SiglipVisionModel
    torch.manual_seed(0); return M.Tagger(SiglipVisionModel(SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, image_size=32, patch_size=8)), 80, layers=1, rank=4, width=32)


def test_starts_as_the_frozen_encoder_and_freezes_it():
    m = tiny(); x = torch.randn(2, 3, 32, 32); assert all(".a." in n or ".b." in n for n in m.trained() if n.startswith("vision.")) and any(n.startswith("vision.") for n in m.trained()); s, a = m(x, maps=True); assert s.shape == (2, 80) and a.shape == (2, 80, 16) and torch.allclose(a.sum(-1), torch.ones(2, 80)) and torch.allclose(m(x), s)
    m(x).sum().backward(); assert all(p.grad is None for n, p in m.named_parameters() if not p.requires_grad)


def test_average_precision():
    assert M.average_precision(np.array([3., 2., 1.]), np.array([True, False, True])) == (1 + 2 / 3) / 2


def test_train_resume_apply(tmp_path, monkeypatch):
    import claim_features
    from lcr import cache, config, data
    rng = np.random.default_rng(0); Y = rng.random((96, 80)) < .1; Y[:, 3] = np.arange(96) % 2; rows = [dict(id=str(k), n=k) for k in range(96)]; picture = lambda k: Image.fromarray(np.full((40, 40, 3), 230 if k % 2 else 20, np.uint8)); Y = Y.astype(np.float32)
    monkeypatch.setattr(M, "OUT", tmp_path); monkeypatch.setattr(M, "HERE", tmp_path); monkeypatch.setattr(M, "build", tiny); monkeypatch.setattr(M, "rows_and_labels", lambda metric: (rows[:64], Y[:64], rows[64:], Y[64:])); monkeypatch.setattr(claim_features, "train_image", lambda r: picture(r["n"])); monkeypatch.setattr(config, "device", lambda: torch.device("cpu"))
    M.train(1, 8, 0, 3e-3); first = torch.load(tmp_path / "tagger_state.pt", weights_only=True)["step"]; M.train(6, 8, 0, 3e-3); assert first == 8 and torch.load(tmp_path / "tagger_state.pt", weights_only=True)["step"] == 48; z = torch.load(tmp_path / "tagger.pt", weights_only=True); assert z["AP"][z["names"][3]] > .95
    monkeypatch.setattr(config, "CACHE", tmp_path); (tmp_path / "pipeline").mkdir(); cache.save_json([dict(id="1"), dict(id="0")], tmp_path / "pipeline/A_cocodev0_lcr4.json"); monkeypatch.setattr(data, "load_image", lambda i: picture(int(i))); M.apply(["cocodev0"], 2, 0); q = np.load(tmp_path / "tag_cocodev0.npz"); assert list(q["ids"]) == ["0", "1"] and q["logits"].shape == (2, 80) and q["logits"][1, 3] > q["logits"][0, 3]
