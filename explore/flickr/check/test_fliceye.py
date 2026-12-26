"""The second Flickr8k eye without a GPU: labels, loss, the whole train / apply / calibrate path on a tiny random encoder, and that eye_system.py can read things instead of COCO objects."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nouns as N  # noqa: E402
import fliceye as M  # noqa: E402
from lcr import config  # noqa: E402


def test_four_answers():
    a = lambda n, *c: N.answer(n, c)[0]
    assert a("dog", "two dogs run", "x") == "said" and a("dog", "an animal sits", "a man") == "near" and a("dog", "a cat sits") == "rival" and a("dog", "a man sits") == "silent" and a("man", "a person sits") == "near" and a("man", "a boy sits") == "rival" and a("shirt", "a man") == "silent" and a("snow", "a snowy hill") == "said"


def test_cells():
    c = lambda n, q, named=False, arm="v2": M.cell(n, tuple(q), named, arm)
    assert c("dog", ["a dog"] * 5) == (1, 1) and c("dog", ["a dog"] + ["x"] * 4) == (1, M.ONE) and c("shirt", ["a man"], True) == (0, 0) and c("shirt", ["a man"]) == (0, M.SILENCE) and c("dog", ["a cat"], True) == (0, 1) and c("man", ["a boy"]) == (0, M.ELSEWHERE) and c("shirt", ["a man"], True, "plain") == (0, 1)
    assert c("?man", ["a man", "a man", "a boy", "a person"]) == (2 / 3, 3 / 4) and c("?man", ["a person"])[1] == 0 and c("?man", ["a man"], False, "plain") == (0, 0)


def test_a_rival_takes_belief_from_a_person_who_is_only_somewhere():
    row = {n: 5. for n in M.ASKED} | {"?man": -4., "?boy": 3., "?woman": -5., "?girl": -5.}; P = M.judged(row, 1., 0.); assert P["man"] < .05 and P["boy"] > .9 and P["dog"] > .9 and P["woman"] < .05
    row |= {"?boy": -1.}; assert M.judged(row, 1., 0.)["man"] > .9          # no believed rival, no doubt


@pytest.mark.parametrize("arm", ["v2", "plain"])
def test_train_apply_calibrate(tmp_path, monkeypatch, arm):
    from transformers import SiglipVisionConfig, SiglipVisionModel
    keep = (M.T.F, M.T.OUT, M.T.HERE, M.T.names, M.T.rows_and_labels, M.T.build); monkeypatch.setattr(M.C, "STORE", tmp_path); monkeypatch.setattr(config, "device", lambda: torch.device("cpu")); M.install(arm); full = M.labels
    try:
        fit, Y, held, H = full(arm); assert len(fit) == 5500 and len(held) == 500 and not {r["id"] for r in fit} & {r["id"] for r in held}; j = M.ASKED.index("shirt"); w = np.floor(Y[:, j] / 2) - 1; assert set(np.unique(w)) <= ({0, 10, 80, 100} if arm == "v2" else {100})
        monkeypatch.setattr(M, "labels", lambda a: (fit[:48], Y[:48], held[:16], H[:16])); M.T.build = lambda: (torch.manual_seed(0), M.T.Tagger(SiglipVisionModel(SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, image_size=32, patch_size=8)), len(M.ASKED), layers=1, rank=4, width=32))[1]
        M.T.train(1, 8, 0, 1e-3); ids = X_ids(); monkeypatch.setattr(M.T.cache, "load_json", lambda p, f=M.T.cache.load_json: [dict(id=i) for i in ids] if "pipeline" in str(p) else f(p)); M.T.apply(("B",), 32, 0); monkeypatch.undo(); monkeypatch.setattr(M.C, "STORE", tmp_path)
        L = M.read(arm, "B"); assert len(L) == 500 and len(next(iter(L.values()))) == len(M.ASKED); w, b = M.belief(arm); assert np.isfinite([w, b]).all()
    finally:
        M.T.F, M.T.OUT, M.T.HERE, M.T.names, M.T.rows_and_labels, M.T.build = keep


def X_ids():
    return M.X.held()


def test_eye_system_reads_things():
    import eye_system as Y
    import offlist_extract
    from lcr import claims, subtract
    metric = M.Things(); draft = "a man in a red shirt is standing next to a brown dog and wearing a hat."; seen = {"a": dict.fromkeys(N.NAMES, .9) | dict(shirt=.1)}; J, doubted, _ = Y.pick({"a": draft}, seen, metric, float, np.random.default_rng(0)); assert doubted == {"a": ("shirt", .1)}
    ws = claims.words(draft); at = M.positions(metric, ws); assert ws[at["shirt"]] == "shirt" and ws[at["man"]] == "man"
    with offlist_extract.named("shirt", "shirt"):
        assert "shirt" not in subtract.subtract(draft, "shirt", lambda t: -np.array([len(x) for x in t], float))
    said = lambda t: frozenset(metric.mentions(t)); pool = {"a man in a jacket is standing next to a big dog": -4., "a man with a hat is standing next to a dog": -5.}; B = lambda o: dict(jacket=.2, shirt=.1).get(o, .9); assert Y.first(draft, "shirt", pool, ("", ""), B, said, lambda t: True) == "a man with a hat is standing next to a dog"
