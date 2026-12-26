import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import u_train as U  # noqa: E402
import universal as V  # noqa: E402


def test_auroc_gives_ties_half_credit():
    y = np.array([True, False, True, False]); assert U.auroc(np.zeros(4), y, np.ones(4)) == .5 and U.auroc(np.array([2., 1., 1., 0.]), y, np.ones(4)) == .875


def test_weighted_auroc_equals_the_plain_one_on_repeated_rows():
    rng = np.random.default_rng(0); y = rng.random(300) < .8; s = rng.normal(size=300) + y; w = rng.integers(1, 4, 300); r = np.repeat(np.arange(300), w)
    assert abs(U.auroc(s, y, w.astype(float)) - U.TR.auroc(s[r], y[r])) < 2e-2


def test_every_wrong_image_is_kept_and_the_sample_is_fixed():
    caps = {str(k): dict(wrong=int(k % 10 == 0)) for k in range(4000)}; a = V.kept(caps); assert a == V.kept(dict(reversed(caps.items()))) and all(a[k] == 1 for k, v in caps.items() if v["wrong"])
    others = [k for k in a if not caps[k]["wrong"]]; assert abs(len(others) / 3600 - V.KEEP) < .02 and abs(sum(a.values()) / 4000 - 1) < .1


def test_people_and_words_outside_the_list_are_read_and_orange_is_not():
    from lcr import chair, coco
    X = V.Reader.__new__(V.Reader); X.metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ws, found = X.words("a woman in an orange shirt holds a knife and a cell phone"); assert dict(found) == {"person": 1, "knife": 8, "cell phone": 12}, (ws, found)


def test_training_end_to_end_on_made_up_files(tmp_path, monkeypatch):
    """Files as store() writes them; the detector's region carries the label, so the variants that read it must win and be called "all"."""
    from lcr import cache
    rng = np.random.default_rng(0); names = ["cat", "dog", "knife"]; q = rng.normal(size=(3, 8)).astype(np.float32); caps = {}

    def make(name, n, prefix):
        y = rng.random(n) < .7; query = rng.integers(0, 3, n); s = rng.normal(size=(n, len(V.SCALARS))).astype(np.float32); s[:, 9], s[:, 10] = query == 0, query == 1; ids = [f"{prefix}{i // 2}" for i in range(n)]; im = sorted(set(ids)); rd = rng.normal(size=(n, 8)); rd[:, 0] += 3 * y
        np.savez(tmp_path / f"{name}.npz", hidden=rng.normal(size=(n, 2, 1, 4)).astype(np.float16), region=rng.normal(size=(n, 8)).astype(np.float16), region_det=rd.astype(np.float16), box=np.zeros((n, 4)), query=query, queries=q, names=np.array(names), scalars=s, right=y, key=np.array([(i, "beam", names[k], "") for i, k in zip(ids, query)]), images=np.array(im), image_logits=rng.normal(size=(len(im), 3)))
        return ids, y
    ids, y = make("u_train_0of16", 1200, "t"); wrong = {i for i, v in zip(ids, y) if not v}; [caps.setdefault(i, dict(wrong=int(i in wrong))) for i in ids]; make("u_cocodev0", 40, "d")
    monkeypatch.setattr(U, "D", tmp_path); monkeypatch.setattr(U, "HERE", tmp_path); monkeypatch.setattr(V, "kept", lambda c: {i: 1. for i in caps}); cache.save_json(caps, tmp_path / "u_captions_0of16.json"); U.main()
    R = cache.load_json(tmp_path / "u_report.json"); Z = np.load(tmp_path / "u_scores.npz"); assert R["all"] in ("detector", "both") and R["variants"]["detector"]["auroc"] > R["variants"]["look"]["auroc"] + .1; assert np.allclose(Z["u_cocodev0|all"], Z[f"u_cocodev0|{R['all']}"]) and len(Z["u_cocodev0|key"]) == 40
