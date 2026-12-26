"""Does a trained pathway read what the evidence says? (docs/RETELL_S4_PROTOKOL.md, "reverse"). CPU.

    python scripts/60_interventions.py ours_s4c_lcr4 [ours_cem_lcr4 ...]     # -> results/retell_interventions_B_cal.json

Only images whose evidence the intervention changes are compared, and masking is read on the same images. For the claims whose
decision was turned round: how often the word is in the caption under the real, the turned and no evidence.
"""
import sys

import numpy as np

import _common  # noqa: F401
from lcr import cache, claims, config, data, evidence, pipeline
from lcr.region_evidence import partition
from lcr.vocab import KIND

P, th = config.CACHE / "pipeline", pipeline.thresholds()
rows = [r for r in cache.load_json(P / "A_B_lcr4.json") if partition(r["id"]) == "cal"]
rng = np.random.default_rng(415)


def paired(diff, img, n=2000):
    """Mean of claim-level differences with an image-clustered bootstrap interval."""
    ids = np.unique(img); s = np.array([diff[img == i].sum() for i in ids]); k = np.array([(img == i).sum() for i in ids])
    w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n)
    return dict(diff=float(diff.mean()), ci95=[float(v) for v in np.quantile((w @ s) / (w @ k), [.025, .975])])


out = {}
for name in sys.argv[1:]:
    cap = {c: cache.load_json(P / f"retell_eval_B_cal_{name}{'' if c == 'real' else '@' + c}.json")["captions"] for c in ("real", "masked", "false", "reverse")}
    named = {c: {i: {x.cls for x in claims.extract(t)} for i, t in g.items()} for c, g in cap.items()}
    contra = [r["id"] for r in rows if any(x["verdict"] == "contradicted" for x in evidence.records_for(r, "ours", th))]
    turned, kinds = set(), dict(keep=[], doubt=[])
    for r in rows:
        for c, x in zip(r["claims"], evidence.records_for(r, "ours", th)):
            if x.get("tau_claim") is None or KIND[x["claim"]] == "person" or x.get("action") not in ("keep", "replace", "remove"):
                continue
            turned.add(r["id"])
            kinds["keep" if x["action"] == "keep" else "doubt"].append((r["id"], *(c["cls"] in named[k][r["id"]] for k in ("real", "reverse", "masked"))))
    share = lambda c, ids: 100 * float(np.mean([cap[c][i] != cap["real"][i] for i in ids]))
    res = dict(false=dict(images=len(contra), changed=share("false", contra), masked_same_images=share("masked", contra)),
               reverse=dict(images=len(turned), changed=share("reverse", sorted(turned)), masked_same_images=share("masked", sorted(turned))))
    for k, v in kinds.items():
        img = np.array([x[0] for x in v]); m = 100 * np.array([x[1:] for x in v], float)
        res[k] = dict(claims=len(v), in_caption=dict(zip(("real", "reverse", "masked"), m.mean(0).round(2).tolist())),
                      reverse_minus_real=paired(m[:, 1] - m[:, 0], img), masked_minus_real=paired(m[:, 2] - m[:, 0], img))
    out[name] = res
    print(name); [print("  ", k, v) for k, v in res.items()]
cache.save_json(dict(split="B_cal (S4 thresholds were fitted on all of B)", systems=out), config.RESULTS / "retell_interventions_B_cal.json")
