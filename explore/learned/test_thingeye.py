"""Only answers that a person gave teach the third eye."""
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import thingeye as M  # noqa: E402
from lcr import chair, coco  # noqa: E402


def test_what_nobody_checked_has_no_gradient():
    s = torch.zeros(2, 3, requires_grad=True); M.loss(s, torch.tensor([[1., 0., -1.], [-1., -1., -1.]])).backward(); assert s.grad[0, 0] < 0 < s.grad[0, 1] and s.grad[0, 2] == 0 and not s.grad[1].any()


def test_labels_follow_the_annotators(monkeypatch, tmp_path):
    import claim_features
    monkeypatch.setattr(M, "STORE", tmp_path); monkeypatch.setattr(M, "FEWEST", 1); monkeypatch.setattr(claim_features, "train_manifest", lambda n: [dict(id=f"train2014_{k}") for k in range(1, 3004)])
    A = dict(names={"1": ["shirt", ["shirt"]], "2": ["hat", ["hat"]], "3": ["dog", ["dog"]]}, images={str(k): [[1], [2, 3]] if k % 2 else [[2, 3], [1]] for k in range(1, 3003)}); monkeypatch.setattr(M, "answers", lambda: A)
    fit, Y, held, Yh = M.labels(chair.Chair.load(coco.ROOT / "chair_synonyms.txt")); assert M.cache.load_json(tmp_path / "names.json") == ["shirt", "hat"] and len(held) == 3000 and len(fit) == 2      # dog belongs to the first eye; the last image was not in LVIS
    for r, y in zip(fit + held, [*Y, *Yh]):
        assert y.tolist() == ([1, 0] if int(r["id"].split("_")[1]) % 2 else [0, 1])
