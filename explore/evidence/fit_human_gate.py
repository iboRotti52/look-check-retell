"""Rota 2: claim table with human object labels from the cached cocofit files, and the gates fitted on it (PLAN.md). CPU, about a minute.

    OMP_NUM_THREADS=2 LCR_DEVICE=cpu .venv/bin/python explore/evidence/fit_human_gate.py [--shards 0 1 2]

Reads data/cache/pipeline/A_cocofit<k>_lcr4{,_capsig,_cons}.json and, if present, _vqaword.json (all shards or none).
Writes explore/evidence/{human_gate.json,cocofit_report.json}. Dev and test files are never opened.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import human_gate as hg  # noqa: E402
from common import auc, boot, fmt, load  # noqa: E402
from lcr import chair, coco, config, subtract, trust  # noqa: E402

CAP, ATT = ["lp", "vis_gain", "entropy"], ["region_margin", "look_excess", "look_weight", "look_area"]
MODELS = {"margin": ["margin"], "share": ["share"], "belief": ["margin", "share"], "+vqa": ["margin", "share", "vqa_word"],
          "+cap": ["margin", "share", *CAP], "+att": ["margin", "share", *ATT], "all": ["margin", "share", *CAP, *ATT, "vqa_word"]}
SMALL, MAX_FLAGS, FOLDS = ("margin", "share", "belief"), 3, 5
SIGN = dict(margin=1, share=1, lp=1, vis_gain=1, entropy=-1, region_margin=1, look_excess=1, look_weight=1, look_area=1, vqa_word=1)
FLICKR = ("S-s4", "S-arb", "S-s4bel", "S-bel", "S-share")


def claim_table(rows, sigs, shares, human, metric, old=None):
    """One dict per eligible claim with a COCO object. rows: records; human(id) -> manifest row (objects, captions)."""
    out = []
    for n, r in enumerate(rows):
        h, sig, share = human(r["id"]), sigs[r["id"]], shares[r["id"]]
        present = {metric.node[o] for o in h["objects"]}; named = {m for t in h["captions"] for m in metric.mentions(t)}
        was = {g: {c["cls"] for c in subtract.flagged(r, sig, share, old, g)} for g in FLICKR} if old else {}
        for c in r["claims"]:
            v = hg.values(c, sig, share)
            o = None if v is None else hg.coco_object(r["draft"], c, metric)
            if o is None:
                continue
            out.append(dict(v, img=n, id=r["id"], cls=c["cls"], obj=o, present=o in present, named=o in named, right=o in present | named,
                            s4=c["rec_att"]["action"] in ("replace", "remove"), **{g: c["cls"] in s for g, s in was.items()}))
    return out


def columns(table):
    return {k: np.array([t[k] for t in table]) for k in table[0]}


def fit(F, feats, label, mask):
    y = F[label][mask]
    if y.all() or not y.any():
        raise ValueError("only one label in a training fold")
    return dict(trust.fit(np.c_[tuple(F[f][mask] for f in feats)].astype(float), y), features=list(feats))


def predict(g, F, mask):
    X = np.c_[tuple(F[f][mask] for f in g["features"])].astype(float)
    return 1 / (1 + np.exp(-(g["w"][0] + (X - g["mu"]) / g["sd"] @ np.array(g["w"][1:]))))


def out_of_fold(F, feats, label, group):
    """P(right) of every claim from a model that saw nothing of its group; NaN if the rest has one label only."""
    p = np.full(len(group), np.nan)
    for g in np.unique(group):
        te = group == g; tr = ~te
        if F[label][tr].all() or not F[label][tr].any():
            continue
        p[te] = predict(fit(F, feats, label, tr), F, te)
    return p


def utility(F, flag, n_images):
    """[per-image wrong flagged - right flagged] -> U with bootstrap 95% interval and standard error."""
    per = np.bincount(F["img"], np.where(flag, np.where(F["right"], -1., 1.), 0.), n_images)
    w = np.random.default_rng(415).multinomial(n_images, np.full(n_images, 1 / n_images), 2000) / n_images * 100
    b = w @ per
    return dict(U=float(100 * per.mean()), ci95=[float(x) for x in np.quantile(b, [.025, .975])], se=float(b.std()),
                wrong=int((flag & ~F["right"]).sum()), right=int((flag & F["right"]).sum())), b


def cap_flags(p, img, t, k=MAX_FLAGS):
    """Claims with p < t, at most k per image, the most distrusted first. Nested in t."""
    order = np.lexsort((p, img)); start = np.r_[True, np.diff(img[order]) != 0]
    pos = np.arange(len(p)) - np.maximum.accumulate(np.where(start, np.arange(len(p)), 0))
    rank = np.empty(len(p), int); rank[order] = pos
    return (p < t) & (rank < k)


def conformal(p, right, img, n_images, alpha, k=MAX_FLAGS):
    """Largest t with E[right flagged - alpha * right objects] <= 0 by conformal risk control (arXiv 2208.02814); None if there is none.
    Per-image loss lies below B = k, is monotone in t, and is <= 0 when nothing is flagged, as the theorem requires."""
    total, best = right.sum(), None
    for t in np.unique(p):
        if (cap_flags(p, img, t, k) & right).sum() - alpha * total + k <= 0:      # (n R + B) / (n + 1) <= 0
            best = float(t)
        else:
            break
    return best


def choose(U, names):
    """Fewest features within one bootstrap standard error of the best out-of-fold U."""
    best = max(names, key=lambda n: U[n]["U"])
    return min((n for n in names if U[n]["U"] >= U[best]["U"] - U[best]["se"]), key=lambda n: (len(MODELS[n]), -U[n]["U"]))


def difference(a, b):
    return [float(np.mean(a - b)), *(float(x) for x in np.quantile(a - b, [.025, .975]))]


def analyse(F, n_images, image_shard, say=print):
    """Everything PLAN.md asks of cocofit. Returns (report, gates)."""
    y, img = F["right"], F["img"]; wrong = int((~y).sum()); rep = dict(images=n_images, claims=len(y), wrong=wrong)
    vqa = bool(np.isfinite(F["vqa_word"]).all())
    usable = [n for n, f in MODELS.items() if vqa or "vqa_word" not in f]
    if wrong < 100:
        usable = [n for n in usable if n in SMALL]
    say(f"{n_images} images, {len(y)} labelled claims, {wrong} wrong; second witness {'present' if vqa else 'absent'}; models: {', '.join(usable)}")
    # 1. single signals
    un, pr = ~F["named"], F["present"]; kept = F["margin"] >= 0; rep["signals"] = {}
    say("\n1. AUROC, high = right: all | RIGHT (nobody named it: present vs absent; biased against salience, see PLAN.md) | MENTION (present: named vs unnamed) | only claims with margin >= 0")
    for f, s in SIGN.items():
        if f == "vqa_word" and not vqa:
            continue
        x, rows = s * F[f], {}
        for n, m, lab in (("all", np.ones(len(y), bool), y), ("RIGHT", un, pr), ("MENTION", pr, F["named"]), ("kept", kept, y)):
            rows[n] = [float(np.ravel(z)[0]) for z in boot(lambda w: auc(x[m], lab[m], w), img[m], 500)] if lab[m].any() and not lab[m].all() else [np.nan] * 3
        rep["signals"][f] = rows; say(f"  {f:14s}" + " | ".join(fmt(r) for r in rows.values()))
    # 2. fitted gates, out of fold
    fold = np.random.default_rng(415).integers(0, FOLDS, n_images)[img]; obj = np.unique(F["obj"], return_inverse=True)[1]
    U, B, P = {}, {}, {}; rep["gates"], rep["leave_class_out"], rep["proxy_label"], rep["kept"] = {}, {}, {}, {}
    everything = np.ones(len(y), bool)
    say("\n2. gates at P < 0.5: U per 100 images, wrong/right flagged | same, class never seen | same features fitted to 'named' | only margin >= 0")
    line = lambda u: f"{u['U']:+.2f}[{u['ci95'][0]:+.2f},{u['ci95'][1]:+.2f}] {u['wrong']}/{u['right']}"
    for n in usable:
        P[n] = out_of_fold(F, MODELS[n], "right", fold); U[n], B[n] = utility(F, cap_flags(P[n], img, .5), n_images)
        lco, _ = utility(F, cap_flags(np.nan_to_num(out_of_fold(F, MODELS[n], "right", obj), nan=1.), img, .5), n_images)
        px, bx = utility(F, cap_flags(out_of_fold(F, MODELS[n], "named", fold), img, .5), n_images)
        kp, _ = utility(F, cap_flags(P[n], img, .5) & kept, n_images)
        rep["gates"][n], rep["leave_class_out"][n], rep["kept"][n] = dict(U[n], auroc=auc(P[n], y)), lco, kp
        rep["proxy_label"][n] = dict(px, human_minus_proxy=difference(B[n], bx))
        say(f"  {n:8s}" + " | ".join(line(u) for u in (U[n], lco, px, kp)))
    rep["flickr_gates"] = {}
    for g in FLICKR:
        if g in F:
            rep["flickr_gates"][g], B[g] = utility(F, F[g], n_images); say(f"  {g:8s}{line(rep['flickr_gates'][g])}   (fitted on Flickr8k, unchanged)")
    # choice and stopping rule
    c = rep["chosen"] = choose(U, usable); unl = "same" if rep["leave_class_out"][c]["U"] > 0 else "s4"
    rivals = [rep["flickr_gates"][g]["U"] for g in ("S-bel", "S-s4") if g in rep["flickr_gates"]]
    rep["dev_run"] = bool(U[c]["U"] > 0 and all(U[c]["U"] > r for r in rivals)); rep["unlabelled"] = unl
    rep["human_minus_flickr"] = {g: difference(B[c], B[g]) for g in rep["flickr_gates"]}
    lo, hi = rep["proxy_label"][c]["human_minus_proxy"][1:]; rep["label_mattered"] = not lo <= 0 <= hi
    say(f"\nchosen: {c} (classes without labels: {unl}); dev run: {rep['dev_run']}; human labels change U against the proxy label: {rep['label_mattered']}")
    # 3. promise
    base = dict(max_flags=MAX_FLAGS, unlabelled=unl); gates = {"S-human": dict(fit(F, MODELS[c], "right", everything), threshold=.5, **base)}
    last = image_shard.max(); cal = image_shard[img] == last; rep["conformal"] = {}
    if last > 0 and (~y[~cal]).any():
        g = fit(F, MODELS[c], "right", ~cal); p = predict(g, F, cal)
        for a in (.02, .05):
            t = conformal(p, y[cal], img[cal], int((image_shard == last).sum()), a); fl = cap_flags(p, img[cal], -np.inf if t is None else t)
            rep["conformal"][str(a)] = dict(threshold=t, wrong=int((fl & ~y[cal]).sum()), of_wrong=int((~y[cal]).sum()), right=int((fl & y[cal]).sum()), of_right=int(y[cal].sum()))
            if t is not None:
                gates[f"S-human-a{round(100 * a)}"] = dict(g, threshold=t, **dict(base, unlabelled="skip"))
            say(f"3. right objects flagged <= {a:.0%}: calibration shard flags {rep['conformal'][str(a)]}")
    return rep, gates


def flickr_audit(gates, labelled):
    """The gate on half B against the blind visual audit (explore/ceilings; one judge, Claude, NOT human). Description only."""
    path = HERE.parent / "ceilings" / "audit_labels.json"
    if not path.exists():
        return None
    lab = {(a["id"], a["cls"]): a["label"] for a in json.loads(path.read_text())}; ids = {i for i, _ in lab}
    sig, cons, vlm = load("A_B_look4_capsig.json"), load("A_B_look4_cons.json"), load("A_B_look4_vlm.json"); out = {}
    for r in load("A_B_lcr4.json"):
        if r["id"] in ids:
            s = hg.with_witness(sig[r["id"]], {c["cls"]: c["vqa_word"] for c in vlm.get(r["id"], {}).get("claims", [])})
            hit = {c["cls"] for c in hg.flagged(r, s, cons[r["id"]]["sample"], dict(human=dict(gates=gates, labelled_classes=labelled)))}
            for c in r["claims"]:
                l = lab.get((r["id"], c["cls"]))
                if l and subtract.eligible(c, s):
                    k = ("labelled class" if c["cls"] in labelled else "unlabelled class", "flagged" if c["cls"] in hit else "kept")
                    out.setdefault("/".join(k), dict(W=0, C=0, U=0))[l] += 1
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--shards", nargs="+", type=int, default=[0, 1, 2]); a = ap.parse_args()
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); rows, sigs, shares, shard = [], {}, {}, []
    stems = [f"A_{coco.split_name(k, 'fit')}_lcr4" for k in a.shards]
    vqa = all((config.CACHE / "pipeline" / f"{s}_vqaword.json").exists() for s in stems)
    for k, s in enumerate(stems):
        part, sig, cons = load(s + ".json"), load(s + "_capsig.json"), load(s + "_cons.json"); w = load(s + "_vqaword.json") if vqa else {}
        rows += part; shard += [k] * len(part); shares.update({i: v["sample"] for i, v in cons.items()})
        sigs.update({i: hg.with_witness(v, w.get(i, {})) for i, v in sig.items()})
    res = config.RESULTS; old = dict(json.loads((res / "retell_belief.json").read_text()), arbiter=json.loads((res / "retell_trust.json").read_text()))
    bundles = {r["bundle_id"] for r in rows}
    if bundles != {old["bundle_id"]}:
        raise SystemExit(f"records come from Check bundle {bundles}")
    F = columns(claim_table(rows, sigs, shares, coco.row, metric, old)); rep, gates = analyse(F, len(rows), np.array(shard))
    from lcr.vocab import KIND, SURFACE_TO_CLASS
    labelled = sorted({c for w, c in SURFACE_TO_CLASS.items() if KIND[c] == "thing" and c != "glasses" and metric.mentions(w)} | set(F["cls"]))
    rep["flickr_audit"] = flickr_audit(gates, labelled); print("\nFlickr8k visual audit (not human), wrong/correct/unclear:", rep["flickr_audit"])
    print("not judged by COCO: draft claims LCR-S may touch in classes without labels:", sum(subtract.eligible(c, sigs[r["id"]]) for r in rows for c in r["claims"]) - len(F["img"]))
    (HERE / "cocofit_report.json").write_text(json.dumps(rep, indent=1))
    (HERE / "human_gate.json").write_text(json.dumps(dict(fitted_on=f"Karpathy val, cocofit shards {a.shards}, human object labels", bundle_id=old["bundle_id"],
                                                         dev_run=rep["dev_run"], labelled_classes=labelled, gates=gates), indent=1))


if __name__ == "__main__":
    main()
