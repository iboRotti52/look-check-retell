"""Texts of the blind judge of the whole system (protocol, "Son sistemin kör hakemi"). CPU.

    python explore/learned/final_judge.py coco0 coco1 coco2 coco3 coco4 NAME:200      # at most 200 random images -> output/judge/final_NAME; then astra_judge.sh final_NAME, final_read.py NAME
"""
import sys

import judge_distinct as J
import lcr_rows as R
from lcr import cache

ARMS = ("B0", "rerank", "LCR")

if __name__ == "__main__":
    import numpy as np
    *stems, name = sys.argv[1:]; most = int(name.partition(":")[2] or 0); name = name.partition(":")[0]; T, n = {}, R.Y.C.words
    for s in stems:
        if not s.startswith("coco"):
            import named
            named.fetch = lambda ids: None                                      # Flickr8k pictures are on this machine
        raw, r = {x["id"]: x["draft"] for x in cache.load_json(R.Y.P / f"A_{s}_lcr4.json")}, R.rows(s); T |= {f"{s}|{i}": t for i in raw if len(set((t := dict(B0=n(raw[i]), rerank=n(r["pool"][i]), LCR=n(r["system"][i]))).values())) > 1}
    print(len(T), "captions,", sum(t["rerank"] != t["LCR"] for t in T.values()), "between the two repairs"); k = sorted(T)
    if most and len(k) > most:                                                  # a random part, fixed in advance
        T = {k[i]: T[k[i]] for i in sorted(np.random.default_rng(415).permutation(len(k))[:most])}
    cache.save_json(T, R.Y.OUT / f"final_texts_{name}.json"); J.make(f"final_{name}", str(R.Y.OUT / f"final_texts_{name}.json"), *ARMS)
