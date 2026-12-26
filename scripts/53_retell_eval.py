"""Final comparison of the Retell systems on one split (docs/RETELL_S4_PROTOKOL.md).

    python scripts/53_retell_eval.py records --split validation     # draft + Look + Check S4 (writes A_<split>_lcr4.json)
    python scripts/53_retell_eval.py fit-trust --split B_cal        # LCR-A's arbiter, fitted on B_fit only (CPU)
    python scripts/53_retell_eval.py guided  --split validation     # B1, LCR-G, LCR-A, LCR-A+ (needs <records>_capsig.json)
    python scripts/53_retell_eval.py control --split validation     # LCR-R: random interventions, as many as LCR-A+ made
    python scripts/53_retell_eval.py trained --split validation --name ours_cem_lcr4   # one trained pathway, 3 conditions
    python scripts/53_retell_eval.py score   --split validation     # tables + paired image bootstrap, CPU only

Splits: B_cal (development), validation (once), test (once, only with results/retell_frozen.json present).
Every rate here is an automatic reference proxy, not a human-verified error rate.
"""
import argparse
import runpy

import numpy as np
import torch

import _common  # noqa: F401
from lcr import cache, claims, config, data, guided, metrics, pipeline, retell, trust
from lcr.captioner import Captioner
from lcr.region_evidence import RegionChecker, partition

P = config.CACHE / "pipeline"
ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["records", "fit-trust", "guided", "control", "trained", "score"])
ap.add_argument("--split", required=True, choices=["B_cal", "validation", "test"])
ap.add_argument("--name", help="trained pathway, e.g. ours_cem_lcr4 (checkpoint retell_<name>_A.pt)")
ap.add_argument("--reference", default="B0", help="system the paired differences are taken against")
a = ap.parse_args()
frozen = config.RESULTS / "retell_frozen.json"
if a.split == "test" and not frozen.exists():
    ap.error(f"test is read once, after the method is frozen in {frozen}")
rec_path = P / ("A_B_lcr4.json" if a.split == "B_cal" else f"A_{a.split}_lcr4.json")
TRUST = config.RESULTS / "retell_trust.json"
# captioner confidence on the same drafts (scripts/21_caption_signals.py)
CAPSIG = {"B_cal": P / "A_B_look4_capsig.json", "validation": P / "A_validation_look4_capsig.json",
          "test": P / "A_test_lcr4_capsig.json"}
out_path = lambda system: P / f"retell_eval_{a.split}_{system}.json"


def rows():
    r = cache.load_json(rec_path)
    return [x for x in r if partition(x["id"]) == "cal"] if a.split == "B_cal" else r


def captioner():
    return Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt"))


def save(system, gens, **meta):
    if out_path(system).exists():
        raise FileExistsError(f"{out_path(system)} exists: each split is evaluated once per system")
    cache.save_json(dict(system=system, captions=gens, bundle_id=RegionChecker.load().bundle["id"], **meta), out_path(system))


if a.stage == "records":
    if rec_path.exists():
        ap.error(f"{rec_path} exists")
    cap = captioner()
    done = [r for r, _ in pipeline.run(cap, data.ids(a.split), region_rule="lcr")]
    cache.save_json(done, rec_path)
    print(len(done), "images ->", rec_path)

elif a.stage == "fit-trust":
    if TRUST.exists():
        ap.error(f"{TRUST} exists")
    sig, x, y = cache.load_json(CAPSIG["B_cal"]), [], []
    for r in cache.load_json(P / "A_B_lcr4.json"):
        if partition(r["id"]) != "fit":
            continue
        present = claims.reference_classes(data.references(r["id"]))
        for c in r["claims"]:
            f = trust.features(c, sig[r["id"]])
            if f is not None:
                x.append(f); y.append(c["cls"] in present)
    m = trust.fit(np.array(x), np.array(y))
    cache.save_json(dict(m, fitted_on="B_fit, automatic reference proxy", bundle_id=RegionChecker.load().bundle["id"]), TRUST)
    print(m)

elif a.stage == "guided":
    rs, cap = rows(), captioner()
    sig, model = cache.load_json(CAPSIG[a.split]), cache.load_json(TRUST)
    b0 = {r["id"]: r["draft"] for r in rs}
    systems = {"LCR-G": rs, "LCR-A": [trust.arbitrate(r, sig[r["id"]], model) for r in rs],
               "LCR-Aplus": [trust.arbitrate(r, sig[r["id"]], model, proactive=True) for r in rs]}
    mm, memo, made = {}, {}, {}
    for name, view in systems.items():
        made[name] = {}
        for r in view:
            plan = guided.plan(r)
            if plan is None:
                continue
            key = (r["id"], plan["prefix"], tuple(plan["banned"]))       # the systems share most proposals
            if key not in memo:
                sp, idx = data.parse_id(r["id"])
                mm.setdefault(sp, cache.open_blip(sp))
                memo[key] = guided.regenerate(cap, torch.from_numpy(np.array(mm[sp][idx])).float().to(cap.dev), plan)
            made[name][r["id"]] = memo[key]
    pairs = sorted({(i, t) for g in made.values() for i, t in g.items()})
    ok = {}
    while pairs:                                                          # one caption per image and pass
        batch = {}
        for i, t in pairs:
            batch.setdefault(i, t)
        ok.update({(r["id"], batch[r["id"]]): guided.accept(r) for r, _ in pipeline.run_lcr(cap, list(batch), texts_by_id=batch)})
        pairs = [q for q in pairs if q not in ok]
    save("B0", b0)
    save("B1", {r["id"]: guided.b1(r) for r in rs})
    for name, g in made.items():
        kept = {i: t for i, t in g.items() if ok[i, t]}
        save(name, {**b0, **kept}, proposed=len(g), accepted=len(kept))
        print(name, "proposed", len(g), "accepted", len(kept))
    save("LCR-G_norecheck", {**b0, **made["LCR-G"]}, proposed=len(made["LCR-G"]))

elif a.stage == "control":
    rs, cap, sig = rows(), captioner(), cache.load_json(CAPSIG[a.split])
    done = cache.load_json(out_path("LCR-Aplus"))["captions"]
    n, mm = sum(done[r["id"]] != r["draft"] for r in rs), {}

    def regenerate(iid, plan):
        sp, idx = data.parse_id(iid)
        mm.setdefault(sp, cache.open_blip(sp))
        return guided.regenerate(cap, torch.from_numpy(np.array(mm[sp][idx])).float().to(cap.dev), plan)

    g = guided.random_control(rs, lambda r, c: trust.features(c, sig[r["id"]]) is not None, n,
                              np.random.default_rng(config.SEED), regenerate)
    save("LCR-R", {**{r["id"]: r["draft"] for r in rs}, **g}, target=n, changed=len(g))
    print("LCR-R changed", len(g), "of target", n)

elif a.stage == "trained":
    if not a.name:
        ap.error("--name is required")
    train = runpy.run_path(str(config.ROOT / "scripts" / "06_train_retell.py"), run_name="retell_train")
    mode = a.name.split("_")[0]
    rs, cap = rows(), captioner()
    pathway = retell.RetellPathway(cap.model).to(cap.dev).install(cap.model.text_decoder)
    state = torch.load(config.CACHE / "ckpt" / f"retell_{a.name}_A.pt", map_location=cap.dev)
    retell.load_pathway_state(pathway, state).eval()
    bank = train["Bank"](rs, RegionChecker.load().queries)
    ids = [r["id"] for r in rs]
    refs = {i: data.references(i) for i in ids}
    for cond in ["real"] + (["masked", "false", "reverse"] if mode == "ours" else []):
        gens, _ = train["evaluate"](cap, pathway, bank, ids, mode, pipeline.thresholds(), refs, condition=cond)
        save(a.name + ("" if cond == "real" else f"@{cond}"), gens, condition=cond)

else:
    rs = rows()
    ids = [r["id"] for r in rs]
    refs = {i: data.references(i) for i in ids}
    present = {i: claims.reference_classes(refs[i]) for i in ids}
    caps = {}
    for f in sorted(P.glob(f"retell_eval_{a.split}_*.json")):
        d = cache.load_json(f)
        caps[d["system"]] = d["captions"]
    from pycocoevalcap.cider.cider import Cider
    tok = lambda s: " ".join(claims.words(s))
    gts = {i: [tok(x) for x in refs[i]] for i in ids}
    per = {}                                   # system -> image x [cider, claims, unsupported claims, trace(5)]
    result = {}
    for name, g in caps.items():
        _, cid = Cider().compute_score(gts, {i: [tok(g[i])] for i in ids})
        m = np.zeros((len(ids), 8))
        for k, (i, r) in enumerate(zip(ids, rs)):
            cl = claims.extract(g[i])
            m[k] = [cid[k], len(cl), sum(c.cls not in present[i] for c in cl), *guided.trace(r, g[i], present[i])]
        per[name] = m
        s = m.sum(0)
        result[name] = dict(**metrics.caption_scores(g, refs), RUOR=100 * s[2] / s[1], claims_per_image=s[1] / len(ids),
                            changed=100 * float(np.mean([g[r["id"]] != r["draft"] for r in rs])),
                            repaired=100 * s[5] / s[4], lost=100 * s[7] / s[6], net=100 * (s[5] - s[7]) / s[3],
                            counts=dict(draft_claims=int(s[3]), unsupported=int(s[4]), repaired=int(s[5]),
                                        supported=int(s[6]), lost=int(s[7])))
    # paired image bootstrap; the CIDEr column keeps this split's document frequencies fixed
    w = np.random.default_rng(config.SEED).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=2000)
    stat = lambda t: dict(CIDEr=t[..., 0] / len(ids), RUOR=100 * t[..., 2] / t[..., 1],
                          net=100 * (t[..., 5] - t[..., 7]) / t[..., 3])
    base = per[a.reference]
    for name, m in per.items():
        full, ref = stat(m.sum(0)), stat(base.sum(0))
        boot, bref = stat(w @ m), stat(w @ base)
        result[name]["vs_" + a.reference] = {
            k: dict(diff=float(full[k] - ref[k]), ci95=[float(x) for x in np.quantile(boot[k] - bref[k], [.025, .975])])
            for k in full}
    for name in caps:
        for cond in ("masked", "false", "reverse"):
            if f"{name}@{cond}" in caps:
                result[name][f"changed_when_{cond}"] = 100 * float(np.mean([caps[name][i] != caps[f"{name}@{cond}"][i] for i in ids]))
    path = config.RESULTS / f"retell_eval_{a.split}_vs_{a.reference}.json"
    cache.save_json(dict(split=a.split, images=len(ids), note="automatic reference proxy; trace excludes person claims",
                         systems=result), path)
    for n, r in result.items():
        print(f"{n:28s} CIDEr {r['CIDEr']:.3f} RUOR {r['RUOR']:.1f} changed {r['changed']:.1f} repaired {r['repaired']:.1f} "
              f"lost {r['lost']:.1f} net {r['net']:+.2f}")
    print("->", path)
