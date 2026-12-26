"""CPU: fit on cocofit, one comparison on cocodev, answer the pre-registered question (PLAN.md).

    python explore/decoding/look_analyse.py        # -> out/look_result.json, and out/look_models.json only after 'signal yes'
"""
import numpy as np

from look_common import ARMS, BASE, DEV, FILLS, FIT, OUT, cache, chair, coco, coco_class, features, load, register, trust

MIN_WRONG, NO_BOUND, B = 100, .02, 2000


def collect(splits, metric, fill="mean"):
    """Labelled claims: feature dicts, right?, image index, IoU(Look box, detector box); and the image count."""
    F, y, g, iou, n = [], [], [], [], 0
    for split in splits:
        rows, sig, share, probe = load(split)
        if set(probe) != {r["id"] for r in rows}:
            raise ValueError(f"{split}: probes do not cover the images")
        for r in rows:
            m = coco.row(r["id"]); truth = metric.ground_truth(m["objects"], m["captions"])
            for c in r["claims"]:
                f, k = features(c, sig[r["id"]], share[r["id"]], probe[r["id"]].get(c["cls"]), fill), coco_class(metric, c["word"])
                if f is not None and k is not None:
                    F.append(f); y.append(k in truth); g.append(n); iou.append(probe[r["id"]][c["cls"]]["iou_look_det"])
            n += 1
    return F, np.array(y, bool), np.array(g, int), np.array(iou, float), n


def matrix(F, names):
    return np.array([[f[k] for k in names] for f in F], float).reshape(len(F), len(names))


def auroc(p, y, w):
    """Weighted AUROC: right claims above wrong ones; ties half."""
    o = np.argsort(p, kind="stable"); p, y, w = p[o], y[o], w[o]
    start = np.r_[True, p[1:] != p[:-1]]; b = np.cumsum(start) - 1
    neg, pos = np.bincount(b, w * ~y), np.bincount(b, w * y)
    below = np.cumsum(neg) - neg
    d = neg.sum() * pos.sum()
    return float((pos * (below + neg / 2)).sum() / d) if d else np.nan


def interval(stat, g, n, level, seed=415):
    rng = np.random.default_rng(seed); v = []
    for _ in range(B):
        v.append(stat(np.bincount(rng.integers(0, n, n), minlength=n)[g].astype(float)))
    lo = (1 - level) / 2
    return dict(value=float(stat(np.ones(len(g)))), ci=[float(q) for q in np.nanquantile(v, [lo, 1 - lo])], level=level)


def compare(fit, dev, arms):
    """Models on the claims where every arm has its features. -> {arm: P(right) on dev}, the models, the dev mask."""
    names = sorted({k for a in arms for k in (*BASE, *ARMS[a])})
    ok = {s: np.isfinite(matrix(d[0], names)).all(1) for s, d in (("fit", fit), ("dev", dev))}
    P_, M = {}, {}
    for a in arms:
        cols = [*BASE, *ARMS[a]]
        M[a] = dict(trust.fit(matrix(fit[0], cols)[ok["fit"]], fit[1][ok["fit"]]), features=cols)
        if not (np.array(M[a]["sd"]) > 0).all():                   # a constant feature would silently look like "no gain"
            raise ValueError(f"{a}: the fit failed; is a feature constant?")
        x = matrix(dev[0], cols)[ok["dev"]]
        P_[a] = np.array([trust.p_supported(M[a], v) for v in x])
    return P_, M, ok


def test(fit, dev, arm, control, extra=()):
    arms = ["base", arm, control, *extra]
    P_, M, ok = compare(fit, dev, arms)
    y, g, n = dev[1][ok["dev"]], dev[2][ok["dev"]], dev[4]
    A = lambda a, w: auroc(P_[a], y, w)
    net = lambda a, w: 100 * float((w * (P_[a] < .5) * np.where(y, -1, 1)).sum()) / n
    pairs = [(arm, "base"), (arm, control), (control, "base"), *[(arm, e) for e in extra], *[(e, "base") for e in extra]]
    return dict(n_dev=dict(right=int(y.sum()), wrong=int((~y).sum())), n_fit=dict(right=int(fit[1][ok["fit"]].sum()), wrong=int((~fit[1][ok["fit"]]).sum())),
                auroc={a: interval(lambda w: A(a, w), g, n, .95) for a in arms},
                gain={f"{a} - {b}": interval(lambda w: A(a, w) - A(b, w), g, n, .975) for a, b in pairs},
                net={a: dict(interval(lambda w: net(a, w), g, n, .95), wrong_flagged=int(((P_[a] < .5) & ~y).sum()),
                             right_flagged=int(((P_[a] < .5) & y).sum())) for a in arms},
                net_gain={f"{a} - {b}": interval(lambda w: net(a, w) - net(b, w), g, n, .975) for a, b in pairs}), M


def verdict(t1, t2, valid):
    """The pre-registered reading, nothing else."""
    low = lambda t, k, f="gain": t[f][k]["ci"][0]
    p1, p2 = (t["n_dev"]["wrong"] >= MIN_WRONG for t in (t1, t2))              # enough wrong dev claims, test by test
    out = dict(valid=valid, enough_wrong_claims=[p1, p2])
    s1 = p1 and valid and low(t1, "look - base") > 0 and low(t1, "look - ctrl") > 0
    s2 = p2 and low(t2, "region - base") > 0 and low(t2, "region - region_other") > 0
    out.update(test1_signal=s1, test2_signal=s2, attention_specific=s1 and low(t1, "look - det") > 0,
               correction=dict(look=s1 and low(t1, "look - base", "net_gain") > 0, region=s2 and low(t2, "region - base", "net_gain") > 0))
    if s1 or s2:
        out["answer"] = "yes"
    elif p1 and p2 and max(t1["gain"]["look - base"]["ci"][1], t2["gain"]["region - base"]["ci"][1]) < NO_BOUND:
        out["answer"] = "no"
    else:
        out["answer"] = "unclear"
    return out


def main():
    register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt")
    fit, dev = collect(FIT, metric), collect(DEV, metric)
    print("claims: fit", len(fit[1]), "wrong", int((~fit[1]).sum()), "| dev", len(dev[1]), "wrong", int((~dev[1]).sum()))
    t1, m1 = test(fit, dev, "look", "ctrl", ("det",)); t2, m2 = test(fit, dev, "region", "region_other", ("region_rand",))
    y, g, n = dev[1], dev[2], dev[4]
    d = {k: matrix(dev[0], [k])[:, 0] for k in ("E_look", "E_look_ctrl", "E_det", "E_det_ctrl", "gap", "gap_other", "gap_rand")}
    mean = lambda v, keep: interval(lambda w: float((w * keep * v).sum() / max((w * keep).sum(), 1e-9)), g, n, .95)
    drop = {}
    for name, a, b in (("look", "E_look", "E_look_ctrl"), ("det", "E_det", "E_det_ctrl")):
        drop[name] = dict(right=mean(d[a] - d[b], y), wrong=mean(d[a] - d[b], ~y))
    valid = drop["look"]["right"]["ci"][0] > 0
    v = verdict(t1, t2, valid)
    single = {}
    for k, x in d.items():
        ok = np.isfinite(x); single[k] = interval(lambda w: auroc((x if k[0] == "E" else -x)[ok], y[ok], w), g[ok], n, .95)
    apart = dev[3] < .5
    second = dict(single_auroc=single, look_box_differs_from_detector_box=float(apart.mean()) if len(apart) else None)
    if (~y[apart]).sum() >= 30:
        cut = ([f for f, k in zip(dev[0], apart) if k], y[apart], g[apart], dev[3][apart], n)
        second["where_boxes_differ"] = test(fit, cut, "look", "ctrl", ("det",))[0]
    second["blur"] = test(collect(FIT, metric, "blur"), collect(DEV, metric, "blur"), "look", "ctrl", ("det",))[0]
    cache.save_json(dict(plan="explore/decoding/PLAN.md", label="human instance annotations or references (CHAIR)", images=dict(fit=fit[4], dev=n),
                         verdict=v, extra_drop_in_own_box=drop, test1=t1, test2=t2, secondary=second), OUT / "look_result.json")
    show = lambda q: f"{q['value']:+.3f} [{q['ci'][0]:+.3f}, {q['ci'][1]:+.3f}]"
    print("drop in Look's box beyond controls (nats): right", show(drop["look"]["right"]), "wrong", show(drop["look"]["wrong"]))
    for t in (t1, t2):
        print("AUROC", {k: show(q) for k, q in t["auroc"].items()}); print("  gain (97.5%)", {k: show(q) for k, q in t["gain"].items()})
        print("  net per 100 images", {k: show(q) + f" {q['wrong_flagged']}/{q['right_flagged']}" for k, q in t["net"].items()})
        print("  net gain (97.5%)", {k: show(q) for k, q in t["net_gain"].items()})
    print("VERDICT", v)
    path = OUT / "look_models.json"; path.unlink(missing_ok=True)
    if v["answer"] == "yes":
        M, arm = (m1, "look") if v["test1_signal"] else (m2, "region")
        cache.save_json(dict(fitted_on="cocofit0-2, human object labels", gates={"S-look": M[arm], "S-lookbase": M["base"]}), path)
        print("gates ->", path)


if __name__ == "__main__":
    main()
