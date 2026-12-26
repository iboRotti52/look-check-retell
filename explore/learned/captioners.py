"""The finished system on drafts of five captioners, cocodev (protocol, "Bitmiş sistem, tanınmayan üç altyazıcıda"). CPU. -> captioners.json"""
import numpy as np

import eye_law as L
import lcr_rows as R
from lcr import cache, chair, coco, config

coco.register(); metric, ev, O = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), L.ev(), {}
for name, tail in (("ours", ""), ("GIT", "-git"), ("ViT-GPT2", "-vitgpt2"), ("BLIP-large", "-blipl"), ("BLIP-2", "-blip2")):
    S = [f"cocodev{k}{tail}" for k in (0, 1)]
    if not all((R.Y.OUT / f"{p}_{s}.json").exists() for s in S for p in ("sys", "verb")):
        continue
    raw = {r["id"]: r["draft"] for s in S for r in cache.load_json(R.Y.P / f"A_{s}_lcr4.json")}; C = {a: {i: t for s in S for i, t in R.rows(s)[a].items()} for a in ("system", "pool", "onepool", "rand")}; man = {i: coco.row(i) for i in raw}; B = np.random.default_rng(415).integers(0, len(raw), (2000, len(raw))); m = {"draft": ev(raw, raw, man, metric)} | {a: ev(c, raw, man, metric) for a, c in C.items()}; ci = lambda x: [round(float(x.mean()), 3), *np.quantile(x[B].mean(1), [.025, .975]).round(3).tolist()]
    O[name] = {a: dict(U=ci(L.C.utility(x)), CHAIR_i=round(float(100 * x[:, 2].sum() / x[:, 1].sum()), 2), recall=round(float(100 * x[:, 5].sum() / x[:, 4].sum()), 2), CIDEr=round(float(x[:, 0].mean()), 4), changed=int(x[:, 6].sum()), removed=[int(x[:, 7].sum()), int(x[:, 8].sum())], added=[int(x[:, 9].sum()), int(x[:, 10].sum())]) for a, x in m.items()}; O[name]["CIDEr change"] = ci(m["system"][:, 0] - m["draft"][:, 0])
    for a, v in O[name].items():
        print(name, a, v)
cache.save_json(O, config.ROOT / "explore/learned/captioners.json")
