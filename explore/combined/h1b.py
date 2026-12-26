"""H1b of the progress report: relative CHAIR_i drop against B0 and B0+ on COCO test (protocol, "Geriye dönük inceleme"). CPU, after final.py.

    python explore/combined/h1b.py [--split dev]      # test -> results/lcr_h1b_test.json; dev = rehearsal
Also descriptive: CHAIR_i without the colour word "orange", and which wrong mentions the gate can reach at all.
"""
import argparse
import re
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE.parents[1] / "scripts")]
import final as F  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

B0PLUS, SYSTEMS = "b0plus_s4c_lcr4", ("LCR-2", "LCR-stack", "LCR-stack@cem")
COLOUR = re.compile(r"\borange (?=and [a-z]+ [a-z]+|(?!and\b|on\b|in\b|is\b|with\b|slices?\b|sitting\b|next\b|juice\b)[a-z]+)")


def relative_drop(a, b, w):
    """100 (1 - CHAIR_i of a / CHAIR_i of b), point value first. a, b: per-image rows of scripts/55; w: weights, row 0 all ones."""
    c = lambda m: (w @ m[:, 2]) / (w @ m[:, 1])
    r = 100 * (1 - c(a) / c(b)); return dict(percent=float(r[0]), ci95=np.quantile(r[1:], [.025, .975]).tolist(), reached=bool(r[0] >= 10))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", choices=["test", "dev"], default="test"); a = ap.parse_args(); coco.register()
    splits = [f"coco{k}" for k in range(5)] if a.split == "test" else list(F.V.SPLITS); config.require_frozen(*splits); F.check_frozen(splits)
    caps = cache.load_json(F.P / f"lcr_final_{'coco' if a.split == 'test' else 'rehearsal'}_captions.json"); drafts = caps["drafts"]; other = {}
    for s in splits:
        other.update(cache.load_json(F.P / f"coco_eval_{s}_{B0PLUS}.json")["captions"])
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = runpy.run_path(str(config.ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair")
    M = {i: coco.row(i) for i in drafts}; score = lambda c: ev["score_captions"](c, drafts, M, metric); N = len(drafts)
    w = np.vstack([np.ones(N), np.random.default_rng(415).multinomial(N, np.full(N, 1 / N), 2000)]); base = {"B0": score(drafts), "B0+": score({i: other[i] for i in drafts})}
    R = dict(split=a.split, images=N, CHAIR_i={n: float(100 * m[:, 2].sum() / m[:, 1].sum()) for n, m in base.items()}, systems={})
    plain = lambda c: {i: COLOUR.sub("", t) for i, t in c.items()}; bare = score(plain(drafts)); R["CHAIR_i"]["B0 without the colour orange"] = float(100 * bare[:, 2].sum() / bare[:, 1].sum())
    for n in SYSTEMS:
        m = score(caps[n]); x = score(plain(caps[n])); R["systems"][n] = {f"vs {b}": relative_drop(m, q, w) for b, q in base.items()} | {"vs B0, without the colour orange": relative_drop(x, bare, w)}
    p = R["systems"][SYSTEMS[0]]; R["H1b"] = {"vs B0": p["vs B0"]["reached"], "vs B0+": p["vs B0+"]["reached"]}
    rows, T, _ = F.load(splits, metric); truth = {i: metric.ground_truth(m["objects"], m["captions"]) for i, m in M.items()}
    wrong = [(i, o) for i, t in drafts.items() for o in metric.mentions(t) if o not in truth[i]]; reach = {(t["id"], t["obj"]) for t in T}
    R["wrong_mentions"] = dict(total=len(wrong), reach_the_gate=sum(x in reach for x in wrong), person=sum(o == "person" for _, o in wrong), orange=sum(o == "orange" for _, o in wrong))
    for k, v in R.items():
        print(k, v)
    cache.save_json(R, config.RESULTS / f"lcr_h1b_{a.split}.json")


if __name__ == "__main__":
    main()
