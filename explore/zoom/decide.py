"""CPU: gates and edits of the COCO run (PLAN.md).

    python explore/zoom/decide.py fit     # cocofit0-2: out-of-fold AUROC and U, gates on all of cocofit -> out/fit.json
    python explore/zoom/decide.py dev     # cocodev0-1, once, only if fit allowed it -> coco_eval_<split>_<system>.json, out/dev.json
"""
import sys

import numpy as np

from lcr_coco import BASE, DEV, FIT, claim_class, coco_metric, features, load, register, truth
from zoom import OUT, P, cache, claims, config, trust
from lcr.region_evidence import GROUP

ARMS = {"base": (), "look": ("look/joint",), "ctrl": ("ctrl/joint",), "det": ("det/joint",), "gone": ("look/joint", "gone")}
SYSTEMS = {"Z-base": ("base", None), "Z-cut": ("look", None), "Z-re": ("look", "re_look"), "Z-rectrl": ("look", "re_ctrl"), "Z-redet": ("look", "re_det"),
           "Z-in": ("look", "in_look"), "Z-inctrl": ("look", "in_ctrl"), "Z-indet": ("look", "in_det")}
CONTROLS, MAIN, B = ("Z-rectrl", "Z-redet", "Z-inctrl", "Z-indet"), ("Z-cut", "Z-re", "Z-in"), 2000
words = lambda t: " ".join(claims.words(t))


def apply(draft, cls, text, op):
    """The edited caption; the draft itself, letter for letter, if nothing changes."""
    new = text["cut"]
    if op and cls not in {c.cls for c in claims.extract(text[op])}:
        new = text[op]
    return draft if words(new) == words(draft) else words(new)


def collect(splits, metric):
    """Claims with label and features, and the images in order."""
    rows, C = [], []
    for split in splits:
        R, sig, share, probe = load(split)
        if set(probe) != {r["id"] for r in R}:
            raise ValueError(f"{split}: the probe does not cover the images")
        for r in R:
            t = truth(metric, r["id"]); rows.append(dict(id=r["id"], split=split, draft=r["draft"], truth=t, bundle=r["bundle_id"]))
            for c in r["claims"]:
                f = features(c, sig[r["id"]], share[r["id"]], probe[r["id"]].get(c["cls"]))
                if f is not None:
                    text = f.pop("text"); f["gone"] = float(c["cls"] not in {x.cls for x in claims.extract(text["re_look"])})
                    C.append(dict(img=len(rows) - 1, cls=c["cls"], group=GROUP[c["cls"]], right=claim_class(metric, c["word"]) in t, f=f, text=text))
    return rows, C


def matrix(C, arm):
    return np.array([[c["f"].get(k, np.nan) for k in (*BASE, *ARMS[arm])] for c in C], float).reshape(len(C), -1)


def fit_arms(C, keep):
    y = np.array([c["right"] for c in C])
    return {a: dict(trust.fit(matrix(C, a)[keep], y[keep]), features=[*BASE, *ARMS[a]]) for a in ARMS}


def predict(M, C):
    return {a: np.array([trust.p_supported(M[a], x) for x in matrix(C, a)]) for a in ARMS}


def usable(C):
    """Claims with every feature of every arm, so that all arms see the same ones."""
    return np.all([np.isfinite(matrix(C, a)).all(1) for a in ARMS], 0)


def out_of_fold(C, n_images, keep, folds=5):
    fold = np.random.default_rng(config.SEED).permutation(n_images)[np.array([c["img"] for c in C])] % folds
    p = {a: np.full(len(C), np.nan) for a in ARMS}
    for k in range(folds):
        q = predict(fit_arms(C, keep & (fold != k)), C)
        for a in ARMS:
            p[a][fold == k] = q[a][fold == k]
    return p


def edit(rows, C, p, keep, op, seed=config.SEED):
    """({image: caption}, {image: caption of the random twin}); one edit per caption, the most doubted claim."""
    worst, out, group = {}, {}, {}
    for j in np.flatnonzero(keep & (p < .5)):
        i = C[j]["img"]
        if i not in worst or p[j] < p[worst[i]]:
            worst[i] = j
    for i, j in worst.items():
        t = apply(rows[i]["draft"], C[j]["cls"], C[j]["text"], op)
        if t != rows[i]["draft"]:
            out[i] = t; group[i] = C[j]["group"]
    pool = {}
    for j in np.random.default_rng(seed).permutation(len(C)):
        if keep[j]:                                                # flagged claims too: a fair draw (explore/redteam/REVIEW.md, F3)
            pool.setdefault(C[j]["group"], []).append(j)
    twin = {}
    for i in sorted(out):
        queue = pool.get(group[i], [])
        while queue:
            c = C[queue.pop()]; d = rows[c["img"]]["draft"]
            if c["img"] in twin:
                continue
            t = apply(d, c["cls"], c["text"], op)
            if t != d:
                twin[c["img"]] = t
                break
    return out, twin


def utility(rows, new, metric):
    """Per image: [removed wrong, removed right, added wrong, added right], as in scripts/55."""
    T = np.zeros((len(rows), 4))
    for i, t in new.items():
        old, now, truth_ = set(metric.mentions(rows[i]["draft"])), set(metric.mentions(t)), rows[i]["truth"]
        gone, came = old - now, now - old
        T[i] = len(gone - truth_), len(gone & truth_), len(came - truth_), len(came & truth_)
    return T


U = lambda T: 100 * (T[:, 0] - T[:, 1] - T[:, 2] + T[:, 3])


def auroc(s, y, w):
    o = np.argsort(s, kind="stable"); s, y, w = s[o], y[o], w[o]
    b = np.cumsum(np.r_[True, s[1:] != s[:-1]]) - 1; neg, pos = np.bincount(b, w * ~y), np.bincount(b, w * y)
    d = neg.sum() * pos.sum()
    return float((pos * (np.cumsum(neg) - neg / 2)).sum() / d) if d else np.nan


def interval(stat, n):
    """stat(weight per image) -> number; image bootstrap."""
    rng = np.random.default_rng(config.SEED); v = [stat(np.bincount(rng.integers(0, n, n), minlength=n).astype(float)) for _ in range(B)]
    return dict(value=float(stat(np.ones(n))), ci95=[float(q) for q in np.nanquantile(v, [.025, .975])])


def report(rows, C, p, keep, metric):
    n, img = len(rows), np.array([c["img"] for c in C]); y = np.array([c["right"] for c in C]); area = np.array([c["f"]["area"] for c in C]); out = {}

    def pairs(k):
        A = lambda a, w: auroc(p[a][k], y[k], w[img[k]])
        g = {f"{a} - {b}": interval(lambda w: A(a, w) - A(b, w), n) for a, b in (("look", "base"), ("look", "ctrl"), ("look", "det"), ("det", "base"), ("ctrl", "base"), ("gone", "look"))}
        return dict(right=int(y[k].sum()), wrong=int((~y[k]).sum()), auroc={a: interval(lambda w: A(a, w), n) for a in ARMS}, gain=g)
    out["witness"] = pairs(keep); small = keep & (area < .15)
    if (~y[small]).sum() >= 30:
        out["witness_small_boxes"] = pairs(small)
    captions, u = {}, {}
    for s, (arm, op) in SYSTEMS.items():
        new, twin = edit(rows, C, p[arm], keep, op); captions[s], captions[s + "@rand"] = new, twin
        T, R = utility(rows, new, metric), utility(rows, twin, metric); u[s] = U(T)
        mean = lambda x: interval(lambda w: float((w * x).sum() / w.sum()), n)
        out[s] = dict(changed=len(new), twin_changed=len(twin), removed_wrong_right=T[:, :2].sum(0).tolist(), added_wrong_right=T[:, 2:].sum(0).tolist(), U=mean(U(T)), minus_twin=mean(U(T) - U(R)))
    out["U_differences"] = {f"{a} - {b}": interval(lambda w: float((w * (u[a] - u[b])).sum() / w.sum()), n)
                            for a, b in (("Z-re", "Z-rectrl"), ("Z-re", "Z-redet"), ("Z-re", "Z-cut"), ("Z-cut", "Z-base"), ("Z-re", "Z-base"),
                                         ("Z-in", "Z-inctrl"), ("Z-in", "Z-indet"), ("Z-in", "Z-cut"), ("Z-in", "Z-re"), ("Z-in", "Z-base"))}
    return out, captions


def show(r):
    q = lambda d: f"{d['value']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
    for k in ("witness", "witness_small_boxes"):
        if k in r:
            print(k, "right", r[k]["right"], "wrong", r[k]["wrong"], "\n  AUROC", {a: q(v) for a, v in r[k]["auroc"].items()}, "\n  gain", {a: q(v) for a, v in r[k]["gain"].items()})
    for s in SYSTEMS:
        d = r[s]; print(f"{s:9s} changed {d['changed']:4d} (twin {d['twin_changed']}) removed wrong/right {d['removed_wrong_right']} added wrong/right {d['added_wrong_right']} U {q(d['U'])} minus twin {q(d['minus_twin'])}")
    print("U differences", {k: q(v) for k, v in r["U_differences"].items()})


def main(stage):
    register(); metric = coco_metric()
    if stage == "fit":
        rows, C = collect(FIT, metric); keep = usable(C); r, _ = report(rows, C, out_of_fold(C, len(rows), keep), keep, metric)
        best = max(MAIN, key=lambda s: r[s]["U"]["value"]); go = r[best]["U"]["value"] > 0
        cache.save_json(dict(images=len(rows), claims=len(C), used=int(keep.sum()), out_of_fold=r, main=best, dev_run=go, gates=fit_arms(C, keep)), OUT / "fit.json")
        show(r); print("main arm:", best, "| dev run:", go)
        return
    if (OUT / "dev.json").exists():
        raise SystemExit("dev was already read once: out/dev.json")
    F = cache.load_json(OUT / "fit.json")
    if not F["dev_run"]:
        raise SystemExit("stopping rule: out-of-fold U is not above 0, dev is not opened")
    rows, C = collect(DEV, metric); keep = usable(C); r, captions = report(rows, C, predict(F["gates"], C), keep, metric)
    for s, new in captions.items():
        for split in DEV:
            caps = {x["id"]: new.get(i, x["draft"]) for i, x in enumerate(rows) if x["split"] == split}
            where = OUT / "controls" if s.startswith(CONTROLS) else P
            cache.save_json(dict(system=s, captions=caps, bundle_id=rows[0]["bundle"]), where / f"coco_eval_{split}_{s}.json")
    cache.save_json(dict(images=len(rows), claims=len(C), used=int(keep.sum()), main=F["main"], result=r), OUT / "dev.json"); show(r)


if __name__ == "__main__":
    main(sys.argv[1])
