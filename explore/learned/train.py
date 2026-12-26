"""Train the learned Check on train2014 claims and score every claim of our own splits (protocol, "Öğrenilmiş Check"). GPU or CPU.

    python explore/learned/train.py            # -> data/cache/learned/{scores.npz, model.pt, report.json}
Everything is chosen inside train2014 with image-grouped folds; no label of cocofit or dev is read here.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from lcr import cache, config  # noqa: E402

D, FOLDS, PCA = config.CACHE / "learned", 5, 256
VARIANTS = {"signals": ("scalars",), "hidden": ("scalars", "hidden"), "region": ("scalars", "region"), "all": ("scalars", "hidden", "region")}
GRID = [("linear", l2) for l2 in (1e-4, 1e-3, 1e-2, 1e-1)] + [("mlp", dr) for dr in (.3, .6)]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(files):
    Z = [np.load(f) for f in files]; get = lambda k: np.concatenate([z[k] for z in Z]); q = Z[0]["queries"][get("query")]; r = get("region").astype(np.float32); h = get("hidden").astype(np.float32)
    return dict(scalars=get("scalars").astype(np.float32), hidden=h.reshape(len(h), -1), region=np.c_[r, q, r * q], right=get("right"), key=get("key"))


class Reduce:
    """Standardise; project the two wide blocks on their leading directions, learned on the training claims."""
    def fit(self, X, blocks):
        self.p, self.blocks = {}, blocks
        for b in blocks:
            x = torch.tensor(X[b], device=dev); mu, sd = x.mean(0), x.std(0) + 1e-6; z = (x - mu) / sd; V = None
            if b != "scalars":
                torch.manual_seed(0); V = torch.pca_lowrank(z, q=max(4, min(PCA, z.shape[1], len(z) // 20)), center=False, niter=4)[2]; s = (z @ V).std(0) + 1e-6; self.p[b] = (mu, sd, V, s)
            else:
                self.p[b] = (mu, sd, None, None)
        return self

    def __call__(self, X):
        out = []
        for b in self.blocks:
            mu, sd, V, s = self.p[b]; z = (torch.tensor(X[b], device=dev) - mu) / sd; out.append(z if V is None else z @ V / s)
        return torch.cat(out, 1)


def fit(x, y, kind, reg, seed=0):
    torch.manual_seed(seed)
    if kind == "linear":
        m = torch.nn.Linear(x.shape[1], 1).to(dev); torch.nn.init.zeros_(m.weight); torch.nn.init.zeros_(m.bias); opt = torch.optim.LBFGS(m.parameters(), max_iter=200, line_search_fn="strong_wolfe")

        def step():
            opt.zero_grad(); loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x)[:, 0], y) + reg * m.weight.square().sum(); loss.backward(); return loss
        opt.step(step); return m
    m = torch.nn.Sequential(torch.nn.Dropout(reg), torch.nn.Linear(x.shape[1], 128), torch.nn.GELU(), torch.nn.Dropout(reg), torch.nn.Linear(128, 1)).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.05); g = torch.Generator().manual_seed(seed)
    for _ in range(12):
        for b in torch.randperm(len(x), generator=g).split(256):
            b = b.to(dev); opt.zero_grad(); torch.nn.functional.binary_cross_entropy_with_logits(m(x[b])[:, 0], y[b]).backward(); opt.step()
    return m.eval()


@torch.no_grad()
def logit(m, x):
    return m.eval()(x)[:, 0]


def auroc(s, y):
    from scipy.stats import rankdata
    r = rankdata(s); n1 = y.sum(); return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (~y).sum()))


def main():
    X = load(sorted(D.glob("train_*of*.npz"))); y = X["right"].astype(bool); t = torch.tensor(y, dtype=torch.float32, device=dev); ids, img = np.unique(X["key"][:, 0], return_inverse=True); fold = np.random.default_rng(415).integers(0, FOLDS, len(ids))[img]; src = X["key"][:, 1]
    R = dict(claims=len(y), wrong=int((~y).sum()), by_source={s: [int((src == s).sum()), int((~y & (src == s)).sum())] for s in ("beam", "n1", "n2")}, variants={}); print({k: R[k] for k in ("claims", "wrong", "by_source")}, flush=True)
    ours = {f.stem: load([f]) for f in sorted([*D.glob("coco*.npz"), *D.glob("cand_*.npz")])}; out, keep = {}, {}
    for name, blocks in VARIANTS.items():
        oof = {g: np.zeros(len(y)) for g in GRID}
        for k in range(FOLDS):
            a, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k); sub = lambda i: {q: X[q][i] for q in blocks}; r = Reduce().fit(sub(a), blocks); xa, xb = r(sub(a)), r(sub(b))
            for g in GRID:
                oof[g][b] = logit(fit(xa, t[a], *g), xb).cpu().numpy()
        loss = {g: float(np.logaddexp(0, np.where(y, -s, s)).mean()) for g, s in oof.items()}; best = min(loss, key=loss.get)
        R["variants"][name] = dict(best=list(best), log_loss=loss[best], auroc=auroc(oof[best], y), auroc_by_source={s: auroc(oof[best][src == s], y[src == s]) for s in ("beam", "n1", "n2")}, grid={f"{a} {b}": v for (a, b), v in loss.items()}); print(name, R["variants"][name], flush=True)
        r = Reduce().fit({q: X[q] for q in blocks}, blocks); x = r({q: X[q] for q in blocks}); models = [fit(x, t, *best, seed=s) for s in range(5 if best[0] == "mlp" else 1)]
        for f, V in ours.items():
            z = r({q: V[q] for q in blocks}); out[f"{f}|{name}"] = torch.stack([logit(m, z) for m in models]).mean(0).cpu().numpy()
        keep[name] = dict(reduce={b: [None if v is None else v.cpu() for v in p] for b, p in r.p.items()}, blocks=blocks, best=best, models=[{k: v.cpu() for k, v in m.state_dict().items()} for m in models])
    for f, V in ours.items():
        out[f"{f}|key"] = V["key"]; out[f"{f}|scalars"] = V["scalars"]
    np.savez_compressed(D / "scores.npz", **out); torch.save(keep, D / "model.pt"); cache.save_json(R, D / "report.json")


if __name__ == "__main__":
    main()
