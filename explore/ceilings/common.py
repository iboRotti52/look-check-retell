"""Shared loader for the exploratory ceiling study (half B only; no model is run)."""
import glob, json, sys
from functools import lru_cache
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
H = Path(__file__).resolve().parent; R = H.parents[1]; sys.path.insert(0, str(R))
from lcr import claims, config, guided, trust, metrics
from lcr.region_evidence import partition
from lcr.vocab import CLASSES, KIND
P = config.CACHE / "pipeline"; IX = {c: i for i, c in enumerate(CLASSES)}
J = lambda f: json.load(open(P / f))

_cols = [f"caption_{i}" for i in range(5)]
_t = [pq.read_table(f, columns=_cols).to_pylist() for f in sorted(glob.glob(str(config.DATA / "flickr8k/data/train-*.parquet")))]
_refs = [[str(r[c]).strip() for c in _cols] for t in _t for r in t]
refs = lambda i: _refs[int(i.split("_")[1])]
rec = J("A_B_lcr4.json"); ids = [r["id"] for r in rec]; row = {r["id"]: r for r in rec}
assert all(i.startswith("train_") for i in ids) and len(_refs) == 6000
sig = J("A_B_look4_capsig.json"); vlm = J("A_B_look4_vlm.json"); cons = J("A_B_look4_cons.json")
ev = np.load(H / "imgev.npz"); X, RAW, tau = ev["X"], ev["RAW"], ev["tau"]; at = {i: n for n, i in enumerate(ids)}
count = {i: {} for i in ids}
for i in ids:
    for r in refs(i):
        for c in claims.reference_classes([r]): count[i][c] = count[i].get(c, 0) + 1
part = {i: partition(i) for i in ids}
CLOTH = set("shirt jacket sweater hat helmet dress shorts pants suit uniform costume vest skirt scarf bikini swimsuit glove boot shoe glasses goggles mask backpack bag headband bandanna".split())
TM = json.load(open(config.RESULTS / "retell_trust.json"))

def flat():
    out = []
    for r in rec:
        v = {c["cls"]: c for c in vlm.get(r["id"], {}).get("claims", [])}
        for c in r["claims"]:
            if c["kind"] == "person": continue
            q = c["rec_att"]; f = trust.features(c, sig[r["id"]])
            s = sig[r["id"]].get(c["cls"], {})
            out.append(dict(id=r["id"], part=part[r["id"]], cls=c["cls"], word=c["word"],
                kind="clothing" if c["cls"] in CLOTH else c["kind"], n=count[r["id"]].get(c["cls"], 0),
                act=q.get("action"), sub=q.get("substitute", ""), box=q.get("box"),
                det=(X[at[r["id"]], IX[c["cls"]]] - tau[IX[c["cls"]]]), p=None if f is None else trust.p_supported(TM, f),
                lp=s.get("lp"), vg=s.get("vis_gain"), ent=s.get("entropy"),
                samp=cons[r["id"]]["sample"].get(c["cls"], 0), beam=cons[r["id"]]["beam"].get(c["cls"], 0),
                vqa=v.get(c["cls"], {}).get("vqa_ens"), itm=v.get(c["cls"], {}).get("itm_drop")))
    return out
