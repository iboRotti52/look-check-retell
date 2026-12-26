"""Exploratory (B only). Image-level S4 evidence for every class: max over proposals of the rival-aware logit,
plus substitutes. No model is run; reads data/cache/owl/train.npz through a memmap. -> explore/ceilings/imgev.npz"""
import sys, zipfile, struct, json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
from lcr import config, region_evidence as re_
from lcr.vocab import CLASSES

def mm(path, key):
    with zipfile.ZipFile(path) as z:
        i = z.getinfo(key + ".npy"); assert i.compress_type == 0
        with open(path, "rb") as f:
            f.seek(i.header_offset); h = f.read(30); n, m = struct.unpack("<HH", h[26:30])
            f.seek(i.header_offset + 30 + n + m)
            v = np.lib.format.read_magic(f)
            shape, fo, dt = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
            return np.memmap(path, dt, "r", f.tell(), shape, order="F" if fo else "C")

b = json.loads(Path(re_.BUNDLE_PATH).read_text())
Q = np.load(config.CACHE / "owl" / b["query_file"]).astype(np.float32); M = re_.set_matrix(b["confusion"])
p = config.CACHE / "owl" / "train.npz"
Z = {k: mm(p, k) for k in ("embeds", "shift", "scale", "count")}
rec = json.load(open(config.CACHE / "pipeline" / "A_B_lcr4.json"))
ids = [r["id"] for r in rec]; X = np.full((len(ids), len(CLASSES)), -99, np.float32); RAW = X.copy()
mu, sd = np.array(b["mu"]), np.array(b["sd"])
for n, i in enumerate(ids):
    j = int(i.split("_")[1]); c = int(Z["count"][j])
    lg = re_.proposal_logits({k: Z[k][j, :c] for k in ("embeds", "shift", "scale")}, Q)
    s = (lg - mu) / sd
    RAW[n] = s.max(0); X[n] = re_.rival_matrix(s, M, b["rival_weight"]).max(0)
np.savez_compressed(Path(__file__).parent / "imgev.npz", ids=np.array(ids), X=X, RAW=RAW,
    tau=np.array([np.nan if t is None else t for t in b["tau"]], float))
# sanity: must equal the stored s_image_veto
d = [abs(X[n, CLASSES.index(c["cls"])] - c["rec_att"]["s_image_veto"]) for n, r in enumerate(rec) for c in r["claims"]
     if c["kind"] != "person" and c["rec_att"].get("region", -1) >= 0]
print("max abs diff vs stored s_image_veto", max(d), "n", len(d))
