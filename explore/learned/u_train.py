"""Train the wide Check on train2014 and score our own splits (protocol, "geniş Check"). GPU or CPU.

    python explore/learned/u_train.py      # -> data/cache/learned/{u_model.pt, u_scores.npz}, explore/learned/u_report.json
Images without a wrong word were kept with probability 0.15 and weigh 1/0.15, so the scores estimate P(right) of the natural drafts.
No label of cocofit or dev is read.
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import train as TR  # noqa: E402
from lcr import cache  # noqa: E402

D, FOLDS, KEEP, dev = TR.D, 5, .15, TR.dev
GROUPS = ("listed", "off", "person")


def load(files):
    Z = [np.load(f) for f in files]; cat = lambda k: np.concatenate([z[k] for z in Z]); names, q = Z[0]["names"], Z[0]["queries"]; key, query = cat("key"), cat("query"); s = cat("scalars").astype(np.float32)
    background = dict(images=cat("images"), logits=cat("image_logits").astype(np.float64)); e = q[query].astype(np.float32); block = lambda r: np.c_[r, e, r * e]; h = cat("hidden").astype(np.float32); group = np.where(s[:, 9] > 0, "person", np.where(s[:, 10] > 0, "listed", "off"))
    return dict(scalars=s, hidden=h.reshape(len(h), -1), region=block(cat("region").astype(np.float32)), detector=block(cat("region_det").astype(np.float32)), group=np.eye(3, dtype=np.float32)[[GROUPS.index(g) for g in group]]), key, cat("right").astype(bool), group, query, background, names


def centre_of(background, key, query, weight, use):
    """Mean best logit of every object over the images in `use` whose drafts do not name it."""
    at = {i: k for k, i in enumerate(background["images"])}; said = np.zeros(background["logits"].shape, bool); said[[at[i] for i in key[:, 0]], query] = True; w = np.array([weight[i] * (i in use) for i in background["images"]])[:, None] * ~said; return (background["logits"] * w).sum(0) / np.maximum(w.sum(0), 1e-9)


def centred(X, query, centre):
    s = X["scalars"].copy(); s[:, 0] -= centre[query]; s[:, 1] -= centre[query]; return dict(X, scalars=s)


class Reduce(TR.Reduce):
    """As in train.py; the group indicators pass unchanged."""
    def fit(self, X, blocks):
        super().fit({b: X[b] for b in blocks if b != "group"}, tuple(b for b in blocks if b != "group")); self.group = "group" in blocks; return self

    def __call__(self, X):
        z = super().__call__(X); return torch.cat([z, torch.tensor(X["group"], device=dev)], 1) if self.group else z


def fit(x, y, w, l2):
    m = torch.nn.Linear(x.shape[1], 1).to(dev); torch.nn.init.zeros_(m.weight); torch.nn.init.zeros_(m.bias); opt = torch.optim.LBFGS(m.parameters(), max_iter=300, line_search_fn="strong_wolfe"); w = w / w.mean()

    def step():
        opt.zero_grad(); loss = (torch.nn.functional.binary_cross_entropy_with_logits(m(x)[:, 0], y, reduction="none") * w).mean() + l2 * m.weight.square().sum(); loss.backward(); return loss
    opt.step(step); return m


def auroc(s, y, w):
    """Weighted AUROC: the chance that a right claim scores above a wrong one; ties count half."""
    v, g = np.unique(s, return_inverse=True); a, b = np.bincount(g, w * y, len(v)), np.bincount(g, w * ~y, len(v)); return float((a * (np.cumsum(b) - b / 2)).sum() / (a.sum() * b.sum()))


def main():
    from universal import kept
    caps = {}
    for f in sorted(D.glob("u_captions_*of??.json")):
        caps |= kept(cache.load_json(f))
    X, key, y, group, query, background, names = load(sorted(D.glob("u_train_*of??.npz"))); w = np.array([caps[i] for i in key[:, 0]]); t, tw = torch.tensor(y, dtype=torch.float32, device=dev), torch.tensor(w, dtype=torch.float32, device=dev); ids, img = np.unique(key[:, 0], return_inverse=True); fold = np.random.default_rng(415).integers(0, FOLDS, len(ids))[img]
    R = dict(images=len(ids), claims=len(y), wrong=int((~y).sum()), by_group={g: [int((group == g).sum()), int((~y & (group == g)).sum())] for g in GROUPS}, variants={}); print({k: v for k, v in R.items() if k != "variants"}, flush=True); keep = {}
    for name, blocks in dict(signals=("scalars", "group"), look=("scalars", "hidden", "region", "group"), detector=("scalars", "hidden", "detector", "group"), both=("scalars", "hidden", "region", "detector", "group")).items():
        oof = {}
        for k in range(FOLDS):
            a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k); Xk = centred(X, query, centre_of(background, key[a], query[a], caps, set(key[a, 0]))); r = Reduce().fit({c: Xk[c][a] for c in blocks}, blocks); xa, xb = r({c: Xk[c][a] for c in blocks}), r({c: Xk[c][b] for c in blocks})
            for l2 in (1e-4, 1e-3, 1e-2):
                oof.setdefault(l2, np.zeros(len(y)))[b] = TR.logit(fit(xa, t[a], tw[a], l2), xb).cpu().numpy()
        loss = {l: float((w * np.logaddexp(0, np.where(y, -s, s))).sum() / w.sum()) for l, s in oof.items()}; best = min(loss, key=loss.get); s = oof[best]
        R["variants"][name] = dict(l2=best, log_loss=loss, auroc=auroc(s, y, w), by_group={g: auroc(s[group == g], y[group == g], w[group == g]) for g in GROUPS}, beam={g: auroc(s[m], y[m], w[m]) for g in GROUPS for m in [(group == g) & (key[:, 1] == "beam")]}); print(name, R["variants"][name], flush=True)
        centre = centre_of(background, key, query, caps, set(background["images"])); Xa = centred(X, query, centre); r = Reduce().fit({c: Xa[c] for c in blocks}, blocks); m = fit(r({c: Xa[c] for c in blocks}), t, tw, best); keep[name] = dict(blocks=blocks, l2=best, reduce={b: [None if v is None else v.cpu() for v in p] for b, p in r.p.items()}, weight=m.weight.detach().cpu()[0], bias=float(m.bias), centre=torch.tensor(centre), names=list(map(str, names)), oof=None)
        for f in sorted(D.glob("u_coco*.npz")):
            Y, k2, _, _, q2, _, _ = load([f]); Y = centred(Y, q2, centre); keep.setdefault("scores", {})[f"{f.stem}|{name}"] = TR.logit(m, r({c: Y[c] for c in blocks})).cpu().numpy(); keep["scores"][f"{f.stem}|key"] = k2; keep["scores"][f"{f.stem}|scalars"] = Y["scalars"]
    R["all"] = min(("look", "detector", "both"), key=lambda n: min(R["variants"][n]["log_loss"].values())); print("all =", R["all"]); keep["all"] = keep[R["all"]]          # chosen on train2014 folds
    for f in sorted(D.glob("u_coco*.npz")):
        keep["scores"][f"{f.stem}|all"] = keep["scores"][f"{f.stem}|{R['all']}"]
    np.savez_compressed(D / "u_scores.npz", **keep.pop("scores", {})); torch.save(keep, D / "u_model.pt"); cache.save_json(R, HERE / "u_report.json")


if __name__ == "__main__":
    main()
