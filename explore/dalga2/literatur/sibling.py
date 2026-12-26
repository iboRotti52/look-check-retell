"""Is the matcher blind only to its sibling? Stored BLIP-ITM scores and stored AI verdicts (agents "sorulmayan", "ne_zaman"), DRAFTS of our captioner (BLIP) against drafts of GIT. Looked at after the results, no rule. CPU -> human.json "sibling" """
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(HERE), str(ROOT)]
import human
from lcr import cache, config
L = lambda f: json.loads(Path(f).read_text()); key = lambda t: "".join(c for c in t.lower() if c.isalnum()); D = {}
for src, tail in (("BLIP, ours", ""), ("GIT", "-git")):
    for s in ("cocofit0", "cocofit1", "cocofit2", "cocodev0", "cocodev1"):
        F = config.CACHE / "pipeline" / f"A_{s}{tail}_lcr4.json"
        if F.exists():
            for r in cache.load_json(F): D.setdefault((r["id"], key(r["draft"])), set()).add(src)
S = {i: {key(t): v for t, v in d.items()} for i, d in L(ROOT / "explore/dalga2/sorulmayan/tmp/itm.json").items()}; T = L(ROOT / "explore/dalga2/ne_zaman/tmp/table.json"); out = {}
def bad(r):
    return float(np.mean([x["y"] for x in r["r"]])) >= .5
for src in ("BLIP, ours", "GIT"):
    R = [dict(image=r["id"], bad=bad(r), itm=-S[r["id"]][key(r["t"])]) for r in T if key(r["t"]) in S.get(r["id"], {}) and D.get((r["id"], key(r["t"]))) == {src} and bad(r) is not None]
    out[src] = human.read(R, "itm") if R else None
human.save(dict(sibling=out)); print(json.dumps(out))
