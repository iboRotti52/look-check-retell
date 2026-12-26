"""Would more training images help the learned Check? train2014 only, image-grouped folds, CPU. -> explore/learned/curve.json"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import torch  # noqa: E402
import train as TR  # noqa: E402
from lcr import cache  # noqa: E402

if __name__ == "__main__":
    TR.dev = torch.device("cpu"); torch.set_num_threads(6); X = TR.load(sorted(TR.D.glob("train_*of*.npz"))); y = X["right"].astype(bool); t = torch.tensor(y, dtype=torch.float32); ids, img = np.unique(X["key"][:, 0], return_inverse=True); rng = np.random.default_rng(415); fold = rng.integers(0, 5, len(ids))[img]; rank = rng.permutation(len(ids))[img] / len(ids); R = {}
    for share in (.125, .25, .5, 1.):
        o = np.zeros(len(y))
        for k in range(5):
            a, b = np.flatnonzero((fold != k) & (rank < share)), np.flatnonzero(fold == k); blocks = TR.VARIANTS["all"]; r = TR.Reduce().fit({c: X[c][a] for c in blocks}, blocks); o[b] = TR.logit(TR.fit(r({c: X[c][a] for c in blocks}), t[a], "linear", 1e-2), r({c: X[c][b] for c in blocks})).numpy()
        R[share] = dict(wrong_in_training=int((~y & (rank < share)).sum() * .8), auroc=TR.auroc(o, y), log_loss=float(np.logaddexp(0, np.where(y, -o, o)).mean()), beam=TR.auroc(o[X["key"][:, 1] == "beam"], y[X["key"][:, 1] == "beam"])); print(share, R[share], flush=True); cache.save_json(R, HERE / "curve.json")
