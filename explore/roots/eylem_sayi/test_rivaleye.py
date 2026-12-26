"""rivaleye.py on made-up captions and a tiny encoder: silence teaches nothing, rivals do; training runs and tells sitting from riding."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import number as N  # noqa: E402
import rivaleye as R  # noqa: E402
import words as W  # noqa: E402


def test_answers():
    t, w = R.answers(["a man rides a horse", "a man sits on a bench", "a red bus", "a man on a horse", "a man is riding"], ["ride", "sit", "eat"]); assert np.allclose(t, [2 / 3, 1 / 3, 0]) and np.allclose(w, [.6, .6, 0])


def test_loss_unpacks():
    s = torch.zeros(1, 3); y = torch.tensor([[1., 1 + 2 * (1 + 100.), 0 + 2 * (1 + 0.)]]); assert torch.isclose(R.loss(s, y), torch.log(torch.tensor(2.)) * 2 / 3)


def test_train(tmp_path, monkeypatch):
    import claim_features
    rows = [dict(id=str(k), n=k, captions=["a man rides a horse", "a horse"] if k % 2 else ["a man sits on a bench", "a man"]) for k in range(60)]; M, T = R.M, R.T
    for a, b, c in ((claim_features, "train_manifest", lambda n: rows), (M, "STORE", tmp_path), (R, "STORE", tmp_path), (M, "FEWEST", 20), (R, "FEWEST", 20), (T, "HELD", 12), (T.config, "device", lambda: torch.device("cpu")), (claim_features, "train_image", lambda r: Image.fromarray(np.full((40, 40, 3), 230 if r["n"] % 2 else 20, np.uint8)))):
        monkeypatch.setattr(a, b, c)
    for k in ("F", "OUT", "HERE", "rows_and_labels", "names", "build"):
        monkeypatch.setattr(T, k, getattr(T, k))
    R.install(); fit, Y, held, Yh = R.labels(); n = R.names(); assert {"?ride", "?sit", "horse"} <= set(n) and Y.shape == (48, len(n)) and Yh.max() == 1
    from transformers import SiglipVisionConfig, SiglipVisionModel
    T.build = lambda: (torch.manual_seed(0), T.Tagger(SiglipVisionModel(SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, image_size=32, patch_size=8)), len(n), layers=1, rank=4, width=32))[1]
    T.train(6, 8, 0, 3e-3); z = torch.load(tmp_path / "tagger.pt", weights_only=True); assert z["names"] == n and z["AP"]["?ride"] > .95


def test_renumber():
    f = N.renumber; assert f("two brown cows drink water", "two brown cows", 3) == "several brown cows drink water" and f("a woman is playing with two dogs", "two dogs", 2) == "a woman is playing with three dogs" and f("two cats are sitting", "two cats", 0) == "a cat is sitting" and f("a man is riding", "a man", 1) == "two men are riding"


def test_words():
    assert [a["lemma"] for a in W.actions("a man is lying on a bench while a dog runs")] == ["lay", "run"] and W.lemma("bowls") is None
