"""Does the second look separate wrong from right words beyond today's signals? cocofit, human object labels. CPU, about a minute.

    python explore/second_look/analyse.py [--shards 0 1 2]      # -> explore/second_look/report.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "evidence"), str(HERE.parents[1])]
import human_gate as hg  # noqa: E402
from lcr import chair, coco, config, subtract, trust  # noqa: E402

P, BASE = config.CACHE / "pipeline", ["margin", "share", "lp", "log_area"]
ARMS = dict(base=BASE, look=[*BASE, "look"], ctrl=[*BASE, "ctrl"], large=[*BASE, "large"], look_large=[*BASE, "look", "large"])
PAIRS = (("look", "base"), ("look", "ctrl"), ("large", "base"), ("look", "large"), ("look_large", "large"))


def table(rows, sigs, shares, human, metric, second, large, classes):
    """One dict per claim COCO can judge. second/large: npz contents of second_look.py."""
    col = {c: j for j, c in enumerate(classes)}
    at = {(i, c): k for k, (i, c) in enumerate(zip(second["ids"], second["cls"]))}
    big = {i: k for k, i in enumerate(large["ids"])} if large is not None else {}
    out = []
    for r in rows:
        h, sig, share = human(r["id"]), sigs[r["id"]], shares[r["id"]]
        truth = metric.ground_truth(h["objects"], h["captions"])
        for c in r["claims"]:
            v = hg.values(c, sig, share)
            o = None if v is None else hg.coco_object(r["draft"], c, metric)
            k = at.get((r["id"], c["cls"]))
            if o is None or k is None:
                continue
            tau, j = c["rec_att"]["tau_claim"], col[c["cls"]]
            out.append(dict(id=r["id"], cls=c["cls"], right=o in truth, margin=v["margin"], share=v["share"], lp=v["lp"], area=v["look_area"],
                            log_area=float(np.log(v["look_area"] + 1e-4)), look=float(second["look"][k, j]) - tau, ctrl=float(second["ctrl"][k, j]) - tau,
                            large=float(large["whole"][big[r["id"]], j]) - tau if big else 0., s4=c["rec_att"]["action"] in ("replace", "remove")))
    return out


def out_of_fold(F, feats, fold):
    X, y, p = np.c_[tuple(F[f] for f in feats)].astype(float), F["right"], np.full(len(F["right"]), np.nan)
    for g in np.unique(fold):
        m = trust.fit(X[fold != g], y[fold != g]); z = (X[fold == g] - m["mu"]) / m["sd"]
        p[fold == g] = 1 / (1 + np.exp(-(m["w"][0] + z @ np.array(m["w"][1:]))))
    return p


def auc(p, y, w):
    """Weighted AUROC, right above wrong; ties count half."""
    o = np.argsort(p, kind="stable"); p, y, w = p[o], y[o], w[o]
    u, inv = np.unique(p, return_inverse=True)
    pos, neg = np.bincount(inv, w * y, len(u)), np.bincount(inv, w * ~y, len(u))
    return float((pos * (np.cumsum(neg) - neg / 2)).sum() / max(pos.sum() * neg.sum(), 1e-12))


def analyse(T, n_boot=1000, seed=415):
    F = {k: np.array([t[k] for t in T]) for k in T[0]}
    ids, img = np.unique(F["id"], return_inverse=True)
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, 5, len(ids))[img]
    y, small = F["right"].astype(bool), F["area"] < .1
    p = {a: out_of_fold(F, f, fold) for a, f in ARMS.items()}
    W = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot).astype(float)[:, img]
    ci = lambda v: [float(x) for x in np.nanquantile(v, [.025, .975])]
    rep = dict(images=len(ids), claims=len(y), wrong=int((~y).sum()), small=dict(claims=int(small.sum()), wrong=int((small & ~y).sum())),
               error_rate_by_area={f"{a}-{b}": [int((~y & (F["area"] >= a) & (F["area"] < b)).sum()), int(((F["area"] >= a) & (F["area"] < b)).sum())]
                                   for a, b in ((0, .03), (.03, .1), (.1, .3), (.3, 1.01))}, s4=[int((F["s4"] & ~y).sum()), int(F["s4"].sum())])
    for name, m in (("all", np.ones(len(y), bool)), ("small", small)):
        if not (y[m].any() and (~y[m]).any()):
            continue
        A = {a: [auc(p[a][m], y[m], w[m]) for w in W] for a in ARMS}
        k = max(int((~y[m]).sum()), 1)                               # flag as many claims as there are wrong ones
        hit = {a: int((~y[m])[np.argsort(p[a][m])[:k]].sum()) for a in ARMS}
        rep[name] = dict(auroc={a: [auc(p[a][m], y[m], np.ones(m.sum())), *ci(A[a])] for a in ARMS}, budget=k, wrong_found_at_budget=hit,
                         difference={f"{a} - {b}": [auc(p[a][m], y[m], np.ones(m.sum())) - auc(p[b][m], y[m], np.ones(m.sum())), *ci(np.subtract(A[a], A[b]))]
                                     for a, b in PAIRS})
    rep["at_half"] = {a: [int(((p[a] < .5) & ~y).sum()), int(((p[a] < .5) & y).sum())] for a in ARMS}      # wrong, right flagged at P < 0.5
    if rep["wrong"] >= 100:
        d = rep["all"]["difference"]
        lb, lc, gb = d["look - base"][1] > 0, d["look - ctrl"][1] > 0, d["large - base"][1] > 0
        rep["decision"] = "second look enters the gate" if lb and lc else "a larger detector, not Look" if gb else "neither: freeze today's signals"
    else:
        rep["decision"] = "fewer than 100 wrong claims: no decision"
    return rep


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--shards", nargs="+", type=int, default=[0, 1, 2]); a = ap.parse_args()
    from lcr import cache
    from lcr.vocab import CLASSES
    coco.register(); metric, T = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), []
    for k in a.shards:
        s = P / f"A_cocofit{k}_lcr4"
        big = Path(f"{s}_large.npz")
        T += table(cache.load_json(Path(f"{s}.json")), cache.load_json(Path(f"{s}_capsig.json")),
                   {i: v["sample"] for i, v in cache.load_json(Path(f"{s}_cons.json")).items()}, coco.row, metric,
                   dict(np.load(f"{s}_second.npz")), dict(np.load(big)) if big.exists() else None, CLASSES)
    rep = analyse(T); cache.save_json(rep, HERE / "report.json"); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
