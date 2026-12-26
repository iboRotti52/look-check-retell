"""Yön U: fit P on human object labels and test every arm out of fold (PLAN.md). CPU, under a minute.

    OMP_NUM_THREADS=1 LCR_DEVICE=cpu .venv/bin/python explore/utility/fit_utility.py                 # cocofit0-2 -> utility_model.json, cocofit_report.json
    OMP_NUM_THREADS=1 LCR_DEVICE=cpu .venv/bin/python explore/utility/fit_utility.py --dry-run       # half-B fit, reference proxy -> dryrun_*.json
Inputs: data/cache/pipeline/<stem>{,_capsig,_cons}.json and <stem>_allscores.npz (extract.py); data/coco/karpathy_fit.json. Dev and test are never opened.
"""
import argparse
import json

import numpy as np

import utility as u
from utility import ARMS, HERE, Judge, config, load, subtract
from lcr.region_evidence import partition

FOLDS, CURVE = 5, (.5, 1., 1.5, 2., 3., 5.)


def counts(judge, rows, truth, caps):
    """(images, 4): wrong removed, right removed, wrong added, right added; distinct objects, as in scripts/55."""
    out = np.zeros((len(rows), 4), int)
    for i, r in enumerate(rows):
        if caps[r["id"]] != r["draft"]:
            a, b = judge.objects(r["draft"]), judge.objects(caps[r["id"]])
            out[i] = [len(a - b - truth[i]), len((a - b) & truth[i]), len(b - a - truth[i]), len((b - a) & truth[i])]
    return out


utility = lambda c: 100. * (c[:, 0] - c[:, 1] - c[:, 2] + c[:, 3])


def interval(x, seed=config.SEED):
    w = np.random.default_rng(seed).multinomial(len(x), np.full(len(x), 1 / len(x)), 2000) / len(x) @ x
    return [float(x.mean()), *(float(v) for v in np.quantile(w, [.025, .975]))]


def reliability(p, y, edges=(0, .1, .3, .5, .7, .9, 1.0001)):
    """[mean P, share right, n] per bin of P, and the Brier score."""
    p, y = np.asarray(p), np.asarray(y, float); b = np.digitize(p, edges) - 1
    return dict(brier=float(((p - y) ** 2).mean()), brier_constant=float(y.var()), bins=[[float(p[b == k].mean()), float(y[b == k].mean()), int((b == k).sum())] for k in range(len(edges) - 1) if (b == k).any()])


def out_of_fold(ss, right, arm, judge, fold):
    """{(row, class): (P_c, substitute)} of every slot, from models that saw no slot of its fold."""
    prob = {}
    for f in range(FOLDS):
        m = u.fit_arm([s for s in ss if fold[s.row] != f], right, arm, judge)
        prob.update({(s.row, s.claim["cls"]): u.probabilities(m, s) for s in ss if fold[s.row] == f})
    return prob


def analyse(rows, ss, truth, judge, old, sigs, shares, say=print):
    right = lambda i, o: o in truth[i]
    y = [right(s.row, s.obj) for s in ss if s.obj]
    rep = dict(images=len(rows), slots=len(ss), judged=len(y), wrong=int(np.sum(np.logical_not(y))), arms={}, reference={})
    say(f"{len(rows)} images, {len(ss)} words that may be edited, {len(y)} judged, {rep['wrong']} wrong")
    fold = np.random.default_rng(config.SEED).integers(0, FOLDS, len(rows)); U, edits, probs = {}, {}, {}

    def row(name, caps, twin=None, logs=None, place="arms"):
        c = counts(judge, rows, truth, caps); U[name] = utility(c)
        r = rep[place][name] = dict(U=interval(U[name]), changed=int(sum(caps[r["id"]] != r["draft"] for r in rows)), removed=c[:, :2].sum(0).tolist(), added=c[:, 2:].sum(0).tolist())
        if twin is not None:
            r["minus_twin"] = interval(U[name] - utility(counts(judge, rows, truth, twin)))
        if logs is not None:
            r["operations"] = {op: sum(g[0] == op for l in logs.values() for g in l) for op in ("cut", "swap")}
        say(f"  {name:12s} U {r['U'][0]:+.2f} [{r['U'][1]:+.2f}, {r['U'][2]:+.2f}] changed {r['changed']:4d} removed {c[:, 0].sum()}w/{c[:, 1].sum()}r added {c[:, 2].sum()}w/{c[:, 3].sum()}r"
            + (f" | minus twin {r['minus_twin'][0]:+.2f} [{r['minus_twin'][1]:+.2f}, {r['minus_twin'][2]:+.2f}]" if twin is not None else "") + (f" | {r['operations']}" if logs is not None else ""))

    say("U per 100 images, edits really made, wording check by the captioner off:")
    for g in ("S-s4", "S-bel"):
        caps = {r["id"]: subtract.edit(r, subtract.flagged(r, sigs[r["id"]], shares[r["id"]], old, g), u.NO_MODEL) for r in rows}
        row(g, caps, place="reference")
    row("S4 as P", u.run(rows, ss, u.s4_prob)[0], place="reference")
    for arm in ARMS:
        o = probs[arm] = out_of_fold(ss, right, arm, judge, fold); prob = lambda s: o[s.row, s.claim["cls"]]
        caps, logs = u.run(rows, ss, prob); edits[arm] = (caps, logs)
        row(arm, caps, u.random_twin(rows, ss, prob, logs), logs)
        done = [s for s in ss if s.obj]; rep["arms"][arm]["claim_calibration"] = reliability([prob(s)[0] for s in done], [right(s.row, s.obj) for s in done])
        subs = [(prob(s)[1][1], right(s.row, judge.word[prob(s)[1][0]])) for s in done if prob(s)[1] and judge.word[prob(s)[1][0]]]
        if subs:
            rep["arms"][arm]["substitute_calibration"] = reliability(*zip(*subs))
    say("P_c out of fold, [mean P, share right, n]:", rep["arms"]["U-full"]["claim_calibration"]["bins"])
    say("P_j of the picked substitute:", rep["arms"]["U-full"].get("substitute_calibration", {}).get("bins"))
    rep["differences"] = {f"{a} minus {b}": interval(U[a] - U[b]) for a, b in (("U-full", "U-cut"), ("U-full", "U-img"), ("U-full", "U-det"), ("U-full", "U-cap"), ("U-full", "S-s4"), ("U-full", "S-bel"), ("U-cut", "S-s4"), ("U-cut", "S-bel"))}
    for k, d in rep["differences"].items():
        say(f"  {k}: {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]")
    rep["curve"] = {}
    for arm in ("U-full", "U-cut"):
        for L in CURVE:
            c = counts(judge, rows, truth, u.run(rows, ss, lambda s: probs[arm][s.row, s.claim["cls"]], L=L)[0]).sum(0).tolist(); rep["curve"][f"{arm} L={L:g}"] = c
            say(f"  {arm} wrong costs {L:g}: removed {c[0]}w/{c[1]}r added {c[2]}w/{c[3]}r")
    main = rep["main"] = "U-full" if U["U-full"].mean() > U["U-cut"].mean() else "U-cut"
    rep["dev_run"] = bool(U[main].mean() > 0 and all(U[main].mean() > U[g].mean() for g in ("S-s4", "S-bel")))
    say(f"main arm {main}; dev run by the plan's rule: {rep['dev_run']}")
    return rep, {a: u.fit_arm(ss, right, a, judge) for a in ARMS}, edits


def read(stems, keep=lambda i: True):
    """Rows, signals, shares and all-class margins of several record files."""
    rows, sigs, shares, X, R = [], {}, {}, [], []
    for s, side in stems:
        part, z = load(f"{s}.json"), np.load(config.CACHE / "pipeline" / f"{s}_allscores.npz"); a, b, st = z["X"], z["R"], z["start"]
        for i, r in enumerate(part):
            if keep(r["id"]):
                rows.append(r); X.append(a[i]); R.append(b[st[i]:st[i + 1]])
        sigs.update(load(f"{side}_capsig.json")); shares.update({i: v["sample"] for i, v in load(f"{side}_cons.json").items()})
    return rows, sigs, shares, X, R


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--shards", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--instances-only", action="store_true", help="sensitivity: a mention in a reference does not count as present; writes only its report")
    a = ap.parse_args(); res = config.RESULTS
    old = dict(json.loads((res / "retell_belief.json").read_text()), arbiter=json.loads((res / "retell_trust.json").read_text()))
    if a.dry_run:
        from common import references
        from lcr import claims
        rows, sigs, shares, X, R = read([("A_B_lcr4", "A_B_look4")], lambda i: partition(i) == "fit"); judge, refs = Judge(), references()
        truth, source, tag = [claims.reference_classes(refs[r["id"]]) for r in rows], "half-B fit, automatic reference proxy, NOT for use", "dryrun"
    else:
        from lcr import chair, coco
        stems = [f"A_{coco.split_name(k, 'fit')}_lcr4" for k in a.shards]; rows, sigs, shares, X, R = read([(s, s) for s in stems])
        judge = Judge(chair.Chair.load(coco.ROOT / "chair_synonyms.txt")); tag = "cocofit" + "_instances" * a.instances_only
        source = f"Karpathy val, cocofit shards {a.shards}, human object labels"
        truth = [judge.metric.ground_truth(h["objects"], [] if a.instances_only else h["captions"]) for h in (coco.row(r["id"]) for r in rows)]
    if {r["bundle_id"] for r in rows} != {old["bundle_id"]}:
        raise SystemExit("records come from another Check bundle")
    rep, models, edits = analyse(rows, u.slots(rows, sigs, shares, X, R, judge), truth, judge, old, sigs, shares)
    write = lambda name, obj: (HERE / name).write_text(json.dumps(obj, indent=1))
    write(f"{tag}_report.json", dict(rep, fitted_on=source))
    write(f"{tag}_edits.json", {arm: [dict(id=r["id"], draft=r["draft"], out=c[r["id"]], edits=l[r["id"]], truth=sorted(truth[i])) for i, r in enumerate(rows) if l[r["id"]]] for arm, (c, l) in edits.items()})
    if tag == "cocofit":
        write("utility_model.json", dict(fitted_on=source, bundle_id=old["bundle_id"], dev_run=rep["dev_run"], main=rep["main"], arms=models))


if __name__ == "__main__":
    main()
