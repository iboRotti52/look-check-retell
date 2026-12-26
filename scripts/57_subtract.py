"""LCR-S systems on one split (docs/RETELL_S4_PROTOKOL.md, "LCR-S").

    python scripts/57_subtract.py fit                              # belief models, B_fit only, CPU
    python scripts/57_subtract.py run --split B_cal --show         # writes retell_eval_B_cal_<system>.json (scripts/53 score)
    python scripts/57_subtract.py run --split cocodev0 cocodev1    # writes coco_eval_<split>_<system>.json (scripts/55 score)

Inputs per split: S4 records, <records>_capsig.json (scripts/21) and <records>_cons.json (scripts/32).
COCO test shards and the Flickr8k test split need results/retell_frozen.json.
"""
import argparse

import numpy as np
import torch

import _common  # noqa: F401
from lcr import cache, claims, coco, config, data, subtract, trust
from lcr.region_evidence import RegionChecker, partition

P, MODELS = config.CACHE / "pipeline", config.RESULTS / "retell_belief.json"
ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["fit", "run"])
ap.add_argument("--split", nargs="+", default=["B_cal"])
ap.add_argument("--show", action="store_true", help="print every edit")
a = ap.parse_args()


def load(split):
    rec = {"B_cal": "A_B_lcr4", "B_fit": "A_B_lcr4"}.get(split, f"A_{split}_lcr4")
    side = {"A_B_lcr4": "A_B_look4", "A_validation_lcr4": "A_validation_look4"}.get(rec, rec)      # same drafts
    rows = cache.load_json(P / f"{rec}.json")
    if split.startswith("B_"):
        rows = [r for r in rows if partition(r["id"]) == split[2:]]
    share = {i: v["sample"] for i, v in cache.load_json(P / f"{side}_cons.json").items()}
    return rows, cache.load_json(P / f"{side}_capsig.json"), share


if a.stage == "fit":
    if MODELS.exists():
        ap.error(f"{MODELS} exists")
    rows, sig, share = load("B_fit")
    x, y = [], []
    for r in rows:
        present = claims.reference_classes(data.references(r["id"]))
        for c in r["claims"]:
            f = subtract.belief_features(c, sig[r["id"]], share[r["id"]])
            if f is not None:
                x.append(f); y.append(c["cls"] in present)
    x, y = np.array(x), np.array(y)
    out = dict(belief=trust.fit(x, y), share=trust.fit(x[:, 1:], y))
    out["belief"]["features"], out["share"]["features"] = ["detector_margin", "sample_share"], ["sample_share"]
    cache.save_json(dict(out, fitted_on="B_fit, automatic reference proxy", bundle_id=RegionChecker.load().bundle["id"]), MODELS)
    print(out)
    raise SystemExit

config.require_frozen(*a.split)
coco.register()
from lcr.captioner import Captioner  # noqa: E402
cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt"))
bundle = RegionChecker.load().bundle["id"]
models = dict(cache.load_json(MODELS), arbiter=cache.load_json(config.RESULTS / "retell_trust.json"))
assert models["bundle_id"] == models["arbiter"]["bundle_id"] == bundle
for split in a.split:
    rows, sig, share = load(split)
    mm, memo = cache.open_blip(data.parse_id(rows[0]["id"])[0]), {}
    if any(r["bundle_id"] != bundle for r in rows):
        raise ValueError(f"{split}: records come from another Check bundle")

    def scorer(iid):
        def score(texts):
            if any((iid, t) not in memo for t in texts):
                emb = torch.from_numpy(np.array(mm[data.parse_id(iid)[1]])).float().to(cap.dev)
                memo.update({(iid, t): v for t, v in zip(texts, subtract.fluency(cap, emb, texts))})
            return np.array([memo[iid, t] for t in texts])
        return score

    systems = {}
    for gate in subtract.GATES:
        bad = {r["id"]: subtract.flagged(r, sig[r["id"]], share[r["id"]], models, gate) for r in rows}
        for rep in ([False, True] if gate == "S-arb" else [False]):
            systems[gate + "+rep" * rep] = {r["id"]: subtract.edit(r, bad[r["id"]], scorer(r["id"]), rep) for r in rows}
        changed = {r["id"] for r in rows if systems[gate][r["id"]] != r["draft"]}
        twin = subtract.random_twin(rows, sig, bad, changed, np.random.default_rng(config.SEED), scorer)
        systems[gate + "@rand"] = {r["id"]: twin.get(r["id"], r["draft"]) for r in rows}
        print(split, gate, "flagged images", sum(map(bool, bad.values())), "changed", len(changed), "twin", len(twin), flush=True)
    kind = "coco_eval" if split.startswith("coco") else "retell_eval"
    for name, caps in systems.items():
        path = P / f"{kind}_{split}_{name}.json"
        if path.exists():
            raise FileExistsError(path)
        cache.save_json(dict(system=name, captions=caps, bundle_id=bundle), path)
        print(split, name, "changed", sum(caps[r["id"]] != r["draft"] for r in rows), "of", len(rows), flush=True)
    if a.show:
        for r in rows:
            for g in ("S-s4", "S-bel"):
                if systems[g][r["id"]] != r["draft"]:
                    print(f"[{g}] {r['id']} {r['draft']}  =>  {systems[g][r['id']]}")
