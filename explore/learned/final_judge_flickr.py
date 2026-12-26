"""As final_judge.py for Flickr8k validation, from the files of the rehearsal (output/reh_exam). -> output/judge/final_flickr"""
from pathlib import Path

import final_judge as F
import named
from lcr import cache, config

F.R.Y.OUT, F.R.Y.P = (config.ROOT / "output/reh_exam" / p for p in ("explore/combined/out", "data/cache/pipeline")); named.fetch = lambda ids: None; T, n = {}, F.R.Y.C.words
for s in ("validation", "validation-git"):
    raw, r = {x["id"]: x["draft"] for x in cache.load_json(F.R.Y.P / f"A_{s}_lcr4.json")}, F.R.rows(s); T |= {f"{s}|{i}": t for i in raw if len(set((t := dict(B0=n(raw[i]), rerank=n(r["pool"][i]), LCR=n(r["system"][i]))).values())) > 1}
p = Path(F.R.Y.OUT) / "final_texts_flickr.json"; cache.save_json(T, p); print(len(T), {s: sum(k.startswith(s + "|") for k in T) for s in ("validation", "validation-git")}); F.J.make("final_flickr", str(p), *F.ARMS)
