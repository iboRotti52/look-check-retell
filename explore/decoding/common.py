"""Shared pieces of the decoding exploration (half B only; nothing here reads validation or test)."""
import glob
import json
import sys
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lcr import cache, claims, config, data, region_evidence as rev  # noqa: E402
from lcr.vocab import CLASS_INDEX, CLASSES, KIND  # noqa: E402

HERE = Path(__file__).resolve().parent
P = config.CACHE / "pipeline"
C = len(CLASSES)


@lru_cache(maxsize=1)
def _captions():
    import pandas as pd
    fs = sorted(glob.glob(str(config.DATA / "flickr8k/data/train-*.parquet")))
    return pd.concat([pd.read_parquet(f, columns=data.CAP_COLS) for f in fs], ignore_index=True)


def references(iid):
    """Same as data.references for train ids, without loading the image bytes."""
    sp, i = data.parse_id(iid)
    assert sp == "train"
    r = _captions().iloc[i]
    return [str(r[c]).strip() for c in data.CAP_COLS]


def npz_mmap(path, name):
    """Memory-map one array of an uncompressed .npz (np.load would read 600 MB)."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(name + ".npy")
        assert info.compress_type == zipfile.ZIP_STORED
    with open(path, "rb") as f:
        f.seek(info.header_offset + 26)
        n, m = np.frombuffer(f.read(4), "<u2")
        f.seek(info.header_offset + 30 + int(n) + int(m))
        ver = np.lib.format.read_magic(f)
        shape, order, dt = (np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0)(f)
        return np.memmap(path, dt, "r", f.tell(), shape, "F" if order else "C")


def bundle():
    b = json.loads(rev.BUNDLE_PATH.read_text())
    tau = np.array([np.nan if t is None else t for t in b["tau"]], float)
    return b, tau


def image_margins(ids):
    """(n, C) S4 image evidence X_c - tau_c of every class (rival-aware maximum over proposals)."""
    b, tau = bundle()
    q = np.load(config.CACHE / "owl" / b["query_file"]).astype(np.float32)
    M = rev.set_matrix(b["confusion"])
    of = [np.flatnonzero(M[k]) for k in range(C)]
    p = cache.owl_path("train")
    z = {k: npz_mmap(p, k) for k in ("embeds", "shift", "scale", "count")}
    out = np.full((len(ids), C), np.nan)
    for r, iid in enumerate(ids):
        i = data.parse_id(iid)[1]
        n = int(z["count"][i])
        lg = rev.proposal_logits({k: np.asarray(z[k][i, :n]) for k in ("embeds", "shift", "scale")}, q).astype(float)
        v = lg.copy()
        for k in range(C):
            if len(of[k]):
                v[:, k] -= b["rival_weight"] * np.maximum(lg[:, of[k]].max(1) - lg[:, k], 0)
        out[r] = v.max(0) if n else np.nan
    return out - tau


def auroc(s, y):
    from scipy.stats import rankdata
    y = np.asarray(y, bool); r = rankdata(s)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())
