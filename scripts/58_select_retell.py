"""The pre-registered choice of the Retell system on COCO dev (docs/RETELL_S4_PROTOKOL.md, "Seçim"). CPU.

    python scripts/58_select_retell.py [--splits cocodev0 cocodev1]

U = 100 x [(hallucinated - real) objects removed - (hallucinated - real) objects added] per image, human object labels.
A system is eligible if U > 0, its CIDEr loss is at most 3% of the draft's, and its U beats its control: its `@rand` twin,
LCR-R for the systems that rewrite, the matched B0+ for a trained pathway. No scored control, no eligibility.
Only the few candidates declared in the protocol can be chosen; 2,000 images cannot rank more. Writes results/retell_selection_dev.json.
"""
import argparse
import runpy

import numpy as np

import _common  # noqa: F401
from lcr import cache, chair, coco, config

CIDER, CHANGED, REM_H, REM_R, ADD_H, ADD_R = 0, 6, 7, 8, 9, 10                       # columns of scripts/55
CANDIDATES = {"S-s4", "S-human", "U-full", "U-cut", "LCR"}     # declared before any dev result; every other system is only a row


def utility(m):
    return 100 * ((m[:, REM_H] - m[:, REM_R]) - (m[:, ADD_H] - m[:, ADD_R]))


def control(s):
    """Name of the system that `s` must beat."""
    if s.startswith("ours_"):
        return s.replace("ours_cem", "b0plus_s4c").replace("ours_", "b0plus_") if "cem" in s else s.replace("ours_", "b0plus_")
    if s.startswith("LCR-") or s == "B1":
        return "LCR-R"
    return s.removesuffix("+rep") + "@rand"


def select(per, n_boot=2000, seed=config.SEED):
    """per: {system: (images, columns)} with B0. -> {system: row}, name of the choice or None."""
    n = len(per["B0"])
    w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot) / n
    ci = lambda x: [float(v) for v in np.quantile(w @ x, [.025, .975])]
    base, out = per["B0"][:, CIDER].mean(), {}
    for s, m in per.items():
        u, twin = utility(m), per.get(control(s))
        out[s] = dict(U=float(u.mean()), ci95=ci(u), CIDEr=float(m[:, CIDER].mean()), cider_change_pct=float(100 * (m[:, CIDER].mean() / base - 1)),
                      changed=int(m[:, CHANGED].sum()), removed=[int(m[:, REM_H].sum()), int(m[:, REM_R].sum())],
                      added=[int(m[:, ADD_H].sum()), int(m[:, ADD_R].sum())])
        if twin is not None:
            d = u - utility(twin)
            out[s]["minus_control"] = dict(control=control(s), diff=float(d.mean()), ci95=ci(d))
        out[s]["eligible"] = bool(s in CANDIDATES and u.mean() > 0 and out[s]["cider_change_pct"] >= -3
                                  and twin is not None and out[s]["minus_control"]["diff"] > 0)
    ok = [s for s in out if out[s]["eligible"]]
    return out, max(ok, key=lambda s: out[s]["U"]) if ok else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", nargs="+", default=["cocodev0", "cocodev1"])
    a = ap.parse_args()
    assert all(s.startswith("cocodev") for s in a.splits)
    coco.register()
    ev = runpy.run_path(str(config.ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair")
    ids, caps, skipped, _ = ev["collect"](a.splits)
    metric, rows = chair.Chair.load(ev["source"]("chair_synonyms.txt")), {i: coco.row(i) for i in ids}
    table, best = select({s: ev["score_captions"](c, caps["B0"], rows, metric) for s, c in caps.items()})
    cache.save_json(dict(images=len(ids), choice=best, not_scored=skipped, systems=table), config.RESULTS / "retell_selection_dev.json")
    for s, r in sorted(table.items(), key=lambda t: -t[1]["U"]):
        t = r.get("minus_control")
        print(f"{'*' if r['eligible'] else ' '} {s:24s} U {r['U']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]  CIDEr {r['CIDEr']:.3f} ({r['cider_change_pct']:+.1f}%)"
              f"  changed {r['changed']:4d}  removed {r['removed'][0]}h/{r['removed'][1]}r  added {r['added'][0]}h/{r['added'][1]}r"
              + (f"  vs {t['control']} {t['diff']:+.2f} [{t['ci95'][0]:+.2f}, {t['ci95'][1]:+.2f}]" if t else ""))
    print("choice:", best, "| not scored:", skipped)


if __name__ == "__main__":
    main()
