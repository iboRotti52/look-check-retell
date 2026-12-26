"""Does the learned Check profit from Look's place? The same region block read at Look's box, at the detector's best box and elsewhere (protocol, "Look'un Check'teki payı").

    python explore/learned/region_control.py extract      # GPU, detector only, train2014; needs the train_*of12.npz of claim_features.py
    python explore/learned/region_control.py report       # GPU or CPU -> explore/learned/region_control.json
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE.parents[1] / "scripts")]
import train as TR  # noqa: E402
from lcr import cache  # noqa: E402

D = TR.D


def iou(box, boxes):
    a = np.maximum(box[:2], boxes[:, :2]); b = np.minimum(box[2:], boxes[:, 2:]); w = np.clip(b - a, 0, None).prod(1); area = lambda x: np.clip(x[..., 2:] - x[..., :2], 0, None).prod(-1); return w / (area(np.asarray(box)) + area(boxes) - w + 1e-9)


def extract():
    from claim_features import train_image, train_manifest
    from lcr import check
    from lcr.region_evidence import RegionChecker, proposal_logits
    Z = [np.load(f) for f in sorted(D.glob("train_*of*.npz"))]; key, region, query = (np.concatenate([z[k] for z in Z]) for k in ("key", "region", "query")); by = {}
    for n, k in enumerate(key):
        by.setdefault(k[0], []).append(n)
    rows = [r for r in train_manifest(12000) if r["id"] in by]; det, chk = check.Detector(), RegionChecker.load(); out = {k: np.zeros_like(region) for k in ("detector", "elsewhere")}; same, found = np.zeros(len(key), bool), np.zeros(len(key)); rng = np.random.default_rng(415)
    with ThreadPoolExecutor(8) as ex:
        for b in range(0, len(rows), 8):
            part = rows[b:b + 8]
            for r, prop in zip(part, det.proposals(list(ex.map(train_image, part)))):
                E, B = np.asarray(prop["embeds"], np.float32), np.asarray(prop["boxes"], np.float32); lg = proposal_logits(prop, chk.queries)
                for n in by[r["id"]]:
                    gap = np.abs(E - region[n].astype(np.float32)).max(1); at = int(gap.argmin()); found[n] = gap[at]; best = int(lg[:, query[n]].argmax()); far = np.flatnonzero(iou(B[at], B) < .1); el = int(rng.choice(far)) if len(far) else int(rng.integers(len(B)))
                    out["detector"][n], out["elsewhere"][n], same[n] = E[best], E[el], best == at
            if b % 800 == 0:
                print(b, "/", len(rows), "largest gap to the stored region", found.max(), flush=True)
    np.savez_compressed(D / "region_control.npz", key=key, same=same, found=found, **out); print("Look's box is the detector's best box:", same.mean())


def report():
    import torch
    X = TR.load(sorted(D.glob("train_*of*.npz"))); C = np.load(D / "region_control.npz"); assert (C["key"] == X["key"]).all() and C["found"].max() < 1e-2; y = X["right"].astype(bool); t = torch.tensor(y, dtype=torch.float32, device=TR.dev); ids, img = np.unique(X["key"][:, 0], return_inverse=True); fold = np.random.default_rng(415).integers(0, TR.FOLDS, len(ids))[img]
    size = X["region"].shape[1] // 3; q = X["region"][:, size:2 * size]; block = lambda r: np.c_[r, q, r * q]; Y = dict(scalars=X["scalars"], hidden=X["hidden"], look=X["region"], detector=block(C["detector"].astype(np.float32)), elsewhere=block(C["elsewhere"].astype(np.float32)))
    # region margins at Look's place are scalars too: leave them out, so that `none` knows nothing about Look
    Y["scalars"] = np.delete(Y["scalars"], [0, 6, 7], 1); sets = dict(none=(), look=("look",), detector=("detector",), elsewhere=("elsewhere",), both=("look", "detector"), hidden=("hidden",), hidden_look=("hidden", "look"), hidden_detector=("hidden", "detector"), hidden_elsewhere=("hidden", "elsewhere")); P, R = {}, dict(claims=len(y), wrong=int((~y).sum()), same_box=float(C["same"].mean()), same_box_wrong=float(C["same"][~y].mean()))
    for name, extra in sets.items():
        blocks, best = ("scalars", *extra), None
        for reg in (1e-3, 1e-2):
            o = np.zeros(len(y))
            for k in range(TR.FOLDS):
                a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k); r = TR.Reduce().fit({c: Y[c][a] for c in blocks}, blocks); o[b] = TR.logit(TR.fit(r({c: Y[c][a] for c in blocks}), t[a], "linear", reg), r({c: Y[c][b] for c in blocks})).cpu().numpy()
            loss = float(np.logaddexp(0, np.where(y, -o, o)).mean()); best = (loss, reg, o) if best is None or loss < best[0] else best
        P[name] = best[2]; R[name] = dict(log_loss=best[0], l2=best[1], auroc=TR.auroc(best[2], y)); print(name, R[name], flush=True)
    order = np.argsort(img, kind="stable"); start = np.r_[0, np.cumsum(np.bincount(img))]; rng = np.random.default_rng(415); draws = []
    for _ in range(1000):
        i = rng.integers(0, len(ids), len(ids)); draws.append(np.concatenate([order[start[j]:start[j + 1]] for j in i]))
    for a, b in (("look", "none"), ("look", "elsewhere"), ("look", "detector"), ("both", "detector"), ("hidden_look", "hidden"), ("hidden_look", "hidden_elsewhere"), ("hidden_look", "hidden_detector")):
        d = [TR.auroc(P[a][s], y[s]) - TR.auroc(P[b][s], y[s]) for s in draws]; R[f"{a} - {b}"] = [round(R[a]["auroc"] - R[b]["auroc"], 4), *np.quantile(d, [.025, .975]).round(4).tolist()]; print(a, "-", b, R[f"{a} - {b}"], flush=True)
    cache.save_json(R, HERE / "region_control.json")


if __name__ == "__main__":
    dict(extract=extract, report=report)[sys.argv[1]]()
