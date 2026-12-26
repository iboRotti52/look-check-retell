"""B_cal scoring with the formulas of scripts/53_retell_eval.py, and the training-free rule executor.

    OMP_NUM_THREADS=2 LCR_DEVICE=cpu python explore/training/scoring.py      # writes rules_B_cal.json, no GPU
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import editing  # noqa: E402
from lcr import cache, claims, config, data, guided, metrics  # noqa: E402
from lcr.region_evidence import partition  # noqa: E402

POLICIES = ("s4", "strict", "head")


def b_rows():
    """(B_fit, B_cal) S4 records. No other split is ever opened here."""
    rows = cache.load_json(config.CACHE / "pipeline" / "A_B_lcr4.json")
    return [r for r in rows if partition(r["id"]) == "fit"], [r for r in rows if partition(r["id"]) == "cal"]


def score(systems, rows, reference="B0", n_boot=2000):
    """systems: {name: {id: caption}}. Same columns, tokeniser, seed and image bootstrap as script 53."""
    from pycocoevalcap.cider.cider import Cider
    ids = [r["id"] for r in rows]
    refs = {i: data.references(i) for i in ids}
    present = {i: claims.reference_classes(refs[i]) for i in ids}
    tok = lambda s: " ".join(claims.words(s))
    gts = {i: [tok(x) for x in refs[i]] for i in ids}
    per, out = {}, {}
    for name, g in systems.items():
        _, cid = Cider().compute_score(gts, {i: [tok(g[i])] for i in ids})
        m = np.zeros((len(ids), 8))
        for k, (i, r) in enumerate(zip(ids, rows)):
            cl = claims.extract(g[i])
            m[k] = [cid[k], len(cl), sum(c.cls not in present[i] for c in cl), *guided.trace(r, g[i], present[i])]
        per[name], s = m, m.sum(0)
        out[name] = dict(**metrics.caption_scores(g, refs), RUOR=100 * s[2] / s[1], claims_per_image=s[1] / len(ids),
                         changed=100 * float(np.mean([tok(g[r["id"]]) != tok(r["draft"]) for r in rows])),
                         repaired=100 * s[5] / s[4], lost=100 * s[7] / s[6], net=100 * (s[5] - s[7]) / s[3],
                         counts=dict(draft_claims=int(s[3]), unsupported=int(s[4]), repaired=int(s[5]),
                                     supported=int(s[6]), lost=int(s[7])))
    w = np.random.default_rng(config.SEED).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot)
    stat = lambda t: dict(CIDEr=t[..., 0] / len(ids), RUOR=100 * t[..., 2] / t[..., 1],
                          net=100 * (t[..., 5] - t[..., 7]) / t[..., 3])
    fr, br = stat(per[reference].sum(0)), stat(w @ per[reference])
    for name, m in per.items():
        f, b = stat(m.sum(0)), stat(w @ m)
        out[name]["vs_" + reference] = {k: dict(diff=float(f[k] - fr[k]), ci95=[float(q) for q in np.quantile(b[k] - br[k], [.025, .975])])
                                        for k in f}
    return out


def show(result):
    for n, r in result.items():
        c = r["counts"]
        print(f"{n:28s} CIDEr {r['CIDEr']:.3f} B4 {r['BLEU-4']:.1f} RUOR {r['RUOR']:.1f} changed {r['changed']:.1f} "
              f"repaired {c['repaired']}/{c['unsupported']} lost {c['lost']}/{c['supported']} net {r['net']:+.2f}", flush=True)


def rule_system(rows, policy):
    """Rule executor under the edit contract; the draft stays where the rules cannot edit cleanly."""
    dec, out, unedited = editing.load_decisions(rows, policy), {}, 0
    for r in rows:
        e = dec.get(r["id"])
        t = editing.rule_edit(r["draft"], e) if e else None
        ok = t is not None and not editing.violations(r["draft"], e, t)
        unedited += bool(e) and not ok
        out[r["id"]] = t if ok else r["draft"]
    return out, dict(instructed=len(dec), unedited=unedited)


def main():
    _, rows = b_rows()
    systems, info = {"B0": {r["id"]: r["draft"] for r in rows}, "B1": {r["id"]: guided.b1(r) for r in rows}}, {}
    ref_out = config.CACHE / "pipeline" / "retell_b0plus_s4_lcr4_B_cal_outputs.json"
    if ref_out.exists():
        systems["B0plus_s4"] = cache.load_json(ref_out)["real"]
    for p in POLICIES:
        systems["rule_" + p], info["rule_" + p] = rule_system(rows, p)
    res = score(systems, rows); show(res)
    cache.save_json(dict(split="B_cal (development)", note="automatic reference proxy, not a human error rate",
                         execution=info, systems=res), HERE / "rules_B_cal.json")


if __name__ == "__main__":
    main()
