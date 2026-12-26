"""Shared, memory-light loading for the EVIDENCE exploration. Half B only; validation/test are never opened."""
import glob, json, os, struct, sys, zipfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); os.environ.setdefault("LCR_DEVICE", "cpu")
P = ROOT / "data/cache/pipeline"
OUT = Path(__file__).resolve().parent


def references():
    """{train id: 5 captions}, reading only the caption columns (no image bytes)."""
    import pyarrow.parquet as pq
    cols, n, out = [f"caption_{i}" for i in range(5)], 0, {}
    for f in sorted(glob.glob(str(ROOT / "data/flickr8k/data/train-*.parquet"))):
        t = pq.read_table(f, columns=cols).to_pydict()
        for j in range(len(t[cols[0]])):
            out[f"train_{n:04d}"] = [str(t[c][j]).strip() for c in cols]; n += 1
    return out


def mmap_npz(path):
    """Memory-map the arrays of an uncompressed .npz instead of loading 620 MB."""
    out = {}
    with zipfile.ZipFile(path) as z, open(path, "rb") as f:
        for i in z.infolist():
            assert i.compress_type == zipfile.ZIP_STORED
            f.seek(i.header_offset); h = f.read(30)
            a, b = struct.unpack("<HH", h[26:30]); f.seek(i.header_offset + 30 + a + b)
            v = np.lib.format.read_magic(f)
            shape, fo, dt = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
            out[i.filename[:-4]] = np.memmap(path, dt, "r", f.tell(), shape, "F" if fo else "C")
    return out


def load(name):
    return json.loads((P / name).read_text())


def auc(s, y, w=None):
    """Weighted Mann-Whitney AUROC with ties; y True = positive."""
    s, y = np.asarray(s, float), np.asarray(y, bool)
    w = np.ones(len(s)) if w is None else np.asarray(w, float)
    u, inv = np.unique(s, return_inverse=True)
    p, n = np.bincount(inv, w * y, len(u)), np.bincount(inv, w * ~y, len(u))
    d = p.sum() * n.sum()
    return float((p * (np.cumsum(n) - n / 2)).sum() / d) if d > 0 else float("nan")


def boot(f, img, B=1000, seed=0):
    """f(weights) -> scalar or vector; image-level bootstrap. Returns point, lo, hi."""
    _, g = np.unique(img, return_inverse=True); G = g.max() + 1; r = np.random.default_rng(seed)
    pt = np.asarray(f(np.ones(len(g))), float)
    bs = np.array([f(np.bincount(r.integers(0, G, G), minlength=G)[g].astype(float)) for _ in range(B)], float)
    return pt, np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)


def fmt(t):
    return " ".join(f"{float(a):+.3f}[{float(b):+.3f},{float(c):+.3f}]" for a, b, c in zip(*map(np.atleast_1d, t)))
