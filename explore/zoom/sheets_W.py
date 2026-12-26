"""Blind sheets of the rewrites: image plus the distinct captions in random order, no view names. Key: out/rewrite_key.json."""
import json, sys, textwrap
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from zoom import OUT, claims, data
D = json.load(open(OUT / "rewrite_1.2.json")); rng = np.random.default_rng(7); items = []
for d in D:
    norm = lambda t: " ".join(claims.words(t)); draft = norm(d["draft"]); new = {}
    for v in ("full", "look", "ctrl", "det"):
        t = norm(d["cand"][f"re_{v}"])
        if t != draft: new.setdefault(t, []).append(v)
    if new:
        caps = [[draft, ["draft"]], *map(list, new.items())]; rng.shuffle(caps); items.append(dict(id=d["id"], cls=d["cls"], caps=caps))
rng.shuffle(items); json.dump(items, open(OUT / "rewrite_key.json", "w"), indent=0)
f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15); dest = Path(sys.argv[1]); dest.mkdir(exist_ok=True)
for s in range(0, len(items), 9):
    sh = Image.new("RGB", (1500, 1500), "white"); dr = ImageDraw.Draw(sh)
    for t, d in enumerate(items[s:s + 9]):
        x, y = t % 3 * 500 + 4, t // 3 * 500; g = data.load_image(d["id"]); g.thumbnail((490, 330)); sh.paste(g, (x, y + 20))
        dr.text((x, y), f"#{s + t}", fill="red", font=f)
        dr.text((x, y + 352), "\n".join(l for k, (c, _) in enumerate(d["caps"]) for l in textwrap.wrap(f"{'abcdef'[k]}) {c}", 66)), fill="black", font=f)
    sh.save(dest / f"w{s // 9}.jpg", quality=86)
print(len(items), sum(len(d["caps"]) - 1 for d in items))
