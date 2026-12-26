"""Every class's S4 margin, image-wide and in each claim's Look regions, from cached OWLv2 proposals. Numpy only, CPU.

    python explore/utility/extract.py A_cocofit0_lcr4 A_cocofit1_lcr4 A_cocofit2_lcr4     # -> data/cache/pipeline/<stem>_allscores.npz
Needs data/cache/owl/{<split>.npz,class_queries_single.npy} and the records. Checked against the drafted words' stored scores.
"""
import sys
import time

import numpy as np

from utility import CLASS_INDEX, Scorer, load, config
from common import mmap_npz
from lcr import cache, data

P = config.CACHE / "pipeline"


def extract(stem):
    path = P / f"{stem}_allscores.npz"
    if path.exists():
        return
    rows, bundle = load(f"{stem}.json"), cache.load_json(config.RESULTS / "lcr_check4_bundle.json")
    if {r["bundle_id"] for r in rows} != {bundle["id"]}:
        raise SystemExit(f"{stem}: records come from another Check bundle")
    f = Scorer(bundle, np.load(config.CACHE / "owl" / bundle["query_file"])); z = mmap_npz(cache.owl_path(data.parse_id(rows[0]["id"])[0]))
    X, R, start, off = np.zeros((len(rows), len(f.tau)), np.float32), [], [0], 0.
    for i, r in enumerate(rows):
        k = data.parse_id(r["id"])[1]; n = int(z["count"][k])
        X[i], reg = f({x: np.asarray(z[x][k, :n]) for x in cache.OWL_FIELDS}, [c["rec_att"].get("region_indices") or [] for c in r["claims"]])
        R.append(reg.astype(np.float32)); start.append(start[-1] + len(reg))
        for c in r["claims"]:
            a = c["rec_att"]
            if c["kind"] != "person" and a.get("tau_claim") is not None and a["action"] != "skip":
                off = max(off, abs(X[i][CLASS_INDEX[c["cls"]]] - (a["s_image_veto"] - a["tau_claim"])))
    if off > .02:
        raise SystemExit(f"{stem}: recomputed margins differ from the records by up to {off:.3f}")
    tmp = path.with_suffix(".tmp.npz"); np.savez_compressed(tmp, X=X, R=np.concatenate(R), start=start); tmp.rename(path)
    print(stem, len(rows), "images, largest difference from the records", round(float(off), 5))


if __name__ == "__main__":
    t = time.time()
    for s in sys.argv[1:]:
        extract(s); print(f"{time.time() - t:.0f} s", flush=True)
