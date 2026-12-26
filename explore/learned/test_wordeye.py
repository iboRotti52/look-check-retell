"""The second eye on a tiny encoder and made-up captions: vocabulary, shares as targets, training and apply through tagger.py."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tagger as T  # noqa: E402
import wordeye as M  # noqa: E402


def test_words_and_shares(tmp_path, monkeypatch):
    import claim_features
    rows = [dict(id=str(k), n=k, captions=["two dogs are running", "a dog runs"] if k % 2 else ["a cat sits on the bed", "a cat is sleeping"]) for k in range(60)]; monkeypatch.setattr(claim_features, "train_manifest", lambda n: rows); monkeypatch.setattr(M, "STORE", tmp_path); monkeypatch.setattr(M, "FEWEST", 20); monkeypatch.setattr(T, "HELD", 12)
    fit, Y, held, Yh = M.labels(); V = M.vocabulary(rows); assert len(fit) == 48 and len(held) == 12 and {"two", "dog", "dogs", "cat"} <= set(V) and not {"a", "the", "is", "on"} & set(V); k = next(n for n, r in enumerate(fit) if r["n"] % 2); assert Y[k, V.index("dogs")] == .5 and Y[k, V.index("cat")] == 0
    from transformers import SiglipVisionConfig, SiglipVisionModel
    tiny = lambda: (torch.manual_seed(0), T.Tagger(SiglipVisionModel(SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, image_size=32, patch_size=8)), len(V), layers=1, rank=4, width=32))[1]
    monkeypatch.setattr(T, "OUT", tmp_path); monkeypatch.setattr(T, "HERE", tmp_path); monkeypatch.setattr(T, "build", tiny); monkeypatch.setattr(T, "rows_and_labels", M.labels); monkeypatch.setattr(T, "names", lambda m: V); monkeypatch.setattr(claim_features, "train_image", lambda r: Image.fromarray(np.full((40, 40, 3), 230 if r["n"] % 2 else 20, np.uint8))); monkeypatch.setattr(T.config, "device", lambda: torch.device("cpu"))
    T.train(6, 8, 0, 3e-3); z = torch.load(tmp_path / "tagger.pt", weights_only=True); assert z["names"] == V and z["AP"]["dogs"] > .95
