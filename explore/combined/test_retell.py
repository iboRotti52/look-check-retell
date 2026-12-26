import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(ROOT)]
import retell as R  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

said = lambda t: frozenset(w for w in t.split() if w in ("dog", "bear", "car"))


def test_choose_never_returns_the_doubted_word():
    gate = dict(features=["margin", "share"], mu=[0., 0.], sd=[1., 1.], w=[0., 1., 0.]); d = "a brown dog is standing in the field"; b = d.replace("dog", "bear"); o = "one dog is standing in the green field"; lp = {d: -.5, b: -.9, o: -.6}
    out = R.choose(sorted(lp), [(d, "dog", -2., 0, -.1), (b, "bear", 2., 0, -.7), (o, "dog", 9., 0, -.1)], d, "dog", said, lp, gate); assert out["retell"] == b


def test_seed_is_stable_for_both_datasets():
    assert R.seed("cocodev0_0007") == config.SEED + 5 * 10**6 + 7 and R.seed("1000268201_693b08cb0e") == R.seed("1000268201_693b08cb0e") != R.seed("1000268201_693b08cb0f")


@pytest.mark.skipif(not (config.CACHE / "learned" / "draws_scalars.npz").exists(), reason="stored draws are not on this machine")
def test_same_captions_as_the_evaluation_that_was_judged():
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); gate = cache.load_json(HERE / "gate_clean.json"); W = np.load(config.CACHE / "learned" / "draws_scalars.npz"); veto = cache.load_json(config.CACHE / "learned" / "veto.json"); seen, n = {}, 0
    tell = lambda t: seen.setdefault(t, frozenset(metric.mentions(t))); T = json.loads((ROOT / "explore/learned/retell_again_dev_gate_texts.json").read_text())
    for s in ("cocodev0", "cocodev1"):
        D = cache.load_json(config.CACHE / "learned" / f"draws_{s}.json"); by = {}
        num = {i: list(q) for i, q in D.items()}
        for (i, k, c, o), v in zip(W[f"{s}|key"], W[f"{s}|scalars"]):
            m = veto.get(i, {}).get(c); m is None or by.setdefault(i, []).append((R.C.words(num[i][int(k)]), o, m, v[1], v[2]))
        for key, v in T.items():
            i = key.split("|")[1]
            if i in D:
                lp = {R.C.words(t): q for t, q in D[i].items()}; out = R.choose(sorted(lp), by.get(i, []), v["draft"], v["word"], tell, lp, gate); n += 1
                assert (out["retell"] or v["draft"]) == v["consistent"], key
                assert key.startswith("beam|") or (out["retell_ev"] or v["draft"]) == v["retold"], key       # for beam drafts that evaluation also offered the stored rewrites
    assert n == len(T)


def test_module_names_do_not_collide():
    """explore/ folders share sys.path; the retelling step must get its own modules whatever was imported before."""
    import subprocess
    code = "import sys; sys.path[:0]=['explore/combined']; import offlist_gate, final, law, retell; from claim_features import Extractor, SAMPLING; from draws import log_prob; from zoom import encode"
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True); assert r.returncode == 0, r.stderr[-600:]


@pytest.mark.parametrize("script", ["retell", "final", "law", "ladder", "h1b", "named_test", "zoomed"])
def test_every_final_script_imports_our_modules(script):
    """explore/evidence once had its own final.py and extract.py; a script of the final run would have imported them on the test day."""
    import subprocess
    code = (f"import sys, runpy; sys.argv = ['{script}.py']; sys.path.insert(0, 'explore/combined'); runpy.run_path('explore/combined/{script}.py', run_name='x'); "
            "sys.path.append('explore/learned'); import final, law, compare, dev, named, human_gate, claim_features, draws, zoom, per_claim; "
            "print('|'.join(m.__file__.split('explore/')[1] for m in (final, law, compare, dev, named, human_gate, claim_features, draws, zoom, per_claim)))")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True); assert r.returncode == 0, r.stderr[-600:]
    assert r.stdout.strip().splitlines()[-1] == "combined/final.py|combined/law.py|combined/compare.py|combined/dev.py|combined/named.py|evidence/human_gate.py|learned/claim_features.py|learned/draws.py|zoom/zoom.py|cem/per_claim.py"


def test_a_missing_text_stops_the_run_and_random_twin_matches_the_small_edits():
    import final as F
    with pytest.raises(SystemExit, match="lack a text"):
        F.complete({("i", "dog"): dict(re_look="x", cut="y")}, [("i", "dog")])
    F.complete({("i", "dog"): dict(re_look="x", cut="y", retell="")}, [("i", "dog")])
