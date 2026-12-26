"""Automatic scores of the finished system with and without the last step "say it once" on cocodev (CPU) -> scores.json"""
import runpy

from common import *
import lcr_rows
from compare import utility
from once import once

ev = runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair")["score_captions"]; R = {}
for c in ("", "-git", "-vitgpt2", "-blipl"):
    S = [lcr_rows.rows(f"cocodev{k}{c}")["system"] for k in (0, 1)]; S = S[0] | S[1]; D = {r["id"]: r["draft"] for k in (0, 1) for r in cache.load_json(config.CACHE / f"pipeline/A_cocodev{k}{c}_lcr4.json")}; O = {i: once(t) for i, t in S.items()}; M = {i: coco.row(i) for i in D}
    a, b = ev(S, D, M, METRIC), ev(O, D, M, METRIC); d = b[:, 0] - a[:, 0]; w = np.random.default_rng(415).integers(0, len(d), (2000, len(d)))
    R[c or "own"] = dict(changed=sum(O[i] != S[i] for i in S), objects_changed=sum(METRIC.mentions(O[i]) != METRIC.mentions(S[i]) for i in S), U=[round(float(utility(x).mean()), 3) for x in (a, b)], CHAIR_i=[round(float(100 * x[:, 2].sum() / x[:, 1].sum()), 3) for x in (a, b)], CIDEr=[round(float(x[:, 0].mean()), 4) for x in (a, b)], CIDEr_gain_ci95=np.quantile(d[w].mean(1), [.025, .975]).round(4).tolist()); print(c or "own", R[c or "own"])
cache.save_json(R, HERE / "scores.json")
