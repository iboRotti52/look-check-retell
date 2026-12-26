"""The left-out pictures, the labels, and that an eye that knows the captions passes the exam."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import home_words as M  # noqa: E402


def test_pictures_and_labels():
    import thing_reader
    fit, held = M.split_ids(); assert len(fit) == 5500 and held == thing_reader.held() and not set(fit) & set(held)
    Y, t, w = M.targets(held[:40]); assert Y.shape[1] + t.shape[1] == len(M.R.names()) and Y.max() <= 1.001 and ((0 <= t) & (t <= 1)).all() and (w > 0).any() and (t[w == 0] == 0).all()


def test_exam(tmp_path, monkeypatch):
    held = M.split_ids()[1][:60]; Y, t, w = M.targets(held); monkeypatch.setattr(M, "split_ids", lambda: ([], held)); monkeypatch.setattr(M, "OUT", tmp_path); monkeypatch.setattr(M, "HERE", tmp_path); rng = np.random.default_rng(0); T = np.hstack([Y, t]); logit = lambda p: np.log(np.clip(p, .02, .98) / np.clip(1 - p, .02, .98))
    np.savez(tmp_path / "held_after.npz", logits=logit(T)); np.savez(tmp_path / "held_before.npz", logits=rng.normal(size=T.shape)); M.exam(); r = M.cache.load_json(tmp_path / "home_words.json"); assert r["gate"] and r["action_auroc"]["after"] > .97 and abs(r["action_auroc"]["before"] - .5) < .12
