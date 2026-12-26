"""Pilot claims on B_fit and blind sheets for the AI judge (Claude, not a human). Strata go to out/judge_key.json only.

    python explore/zoom/sample.py <folder for the sheets>
"""
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from lcr import cache, claims, config, data, subtract  # noqa: E402
from lcr.region_evidence import partition  # noqa: E402

OUT = Path(__file__).parent / "out"; P = config.CACHE / "pipeline"
rows = [r for r in cache.load_json(P / "A_B_lcr4.json") if partition(r["id"]) == "fit"]
sig = cache.load_json(P / "A_B_look4_capsig.json")
seen = {(k["id"], k["cls"]) for k in cache.load_json(ROOT / "explore/ceilings/audit_key.json")}
count = {r["id"]: [claims.reference_classes([t]) for t in data.references(r["id"])] for r in rows}
pool = {}
for r in rows:
    for c in r["claims"]:
        if subtract.eligible(c, sig[r["id"]]) and c["rec_att"].get("regions"):
            n = sum(c["cls"] in s for s in count[r["id"]]); acted = c["rec_att"]["action"] in ("replace", "remove")
            pool.setdefault("named" if n else "unnamed_acted" if acted else "unnamed_kept", []).append(
                dict(id=r["id"], cls=c["cls"], word=c["word"], n=n, draft=r["draft"]))
print({k: len(v) for k, v in pool.items()})
rng = np.random.default_rng(config.SEED)
new = []
for k, m in (("unnamed_acted", 40), ("unnamed_kept", 44), ("named", 24)):
    free = [c for c in pool[k] if (c["id"], c["cls"]) not in seen]
    new += [dict(free[j], stratum=k, N=len(pool[k])) for j in rng.choice(len(free), min(m, len(free)), replace=False)]
rng.shuffle(new)
proxy = [dict(pool[k][j], stratum=k) for k, m in (("unnamed_acted", 84), ("unnamed_kept", 116), ("named", 200))
         for j in rng.choice(len(pool[k]), min(m, len(pool[k])), replace=False)]
json.dump(dict(judge=new, proxy=proxy), open(OUT / "judge_key.json", "w"), indent=0)
dest = Path(sys.argv[1]); dest.mkdir(parents=True, exist_ok=True)
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
for s in range(0, len(new), 9):
    sh = Image.new("RGB", (1500, 1350), "white"); d = ImageDraw.Draw(sh)
    for t, f in enumerate(new[s:s + 9]):
        x, y = t % 3 * 500 + 4, t // 3 * 450
        g = data.load_image(f["id"]); g.thumbnail((490, 385)); sh.paste(g, (x, y + 58))
        d.text((x, y + 2), f"#{s + t}: {f['word'].upper()}", fill="red", font=font)
        d.text((x, y + 20), "\n".join(textwrap.wrap(f["draft"], 60)[:2]), fill="black", font=font)
    sh.save(dest / f"s{s // 9:02d}.jpg", quality=88)
print(len(new), "to judge;", len(proxy), "proxy claims")
