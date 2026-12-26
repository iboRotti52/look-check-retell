"""Blind sheets for amendment 2: draft on top (all arms are edits of it), the distinct edits in random order without arm names. Key: out/in_key.json."""
import json, sys, textwrap
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from zoom import OUT, claims, data
D = json.load(open(OUT / "pilot_in.json")); rng = np.random.default_rng(11); items = []
for d in D:
    norm = lambda t: " ".join(claims.words(t)); new = {}
    for a, t in d["final"].items():
        if norm(t) != norm(d["draft"]): new.setdefault(norm(t), []).append(a)
    if new:
        q = list(new); items.append(dict(id=d["id"], cls=d["cls"], set=d["set"], draft=norm(d["draft"]), caps=[[q[k], new[q[k]]] for k in rng.permutation(len(q))]))
items = [items[k] for k in rng.permutation(len(items))]; json.dump(items, open(OUT / "in_key.json", "w"), indent=0)
f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14); dest = Path(sys.argv[1]); dest.mkdir(exist_ok=True)
for s in range(0, len(items), 12):
    sh = Image.new("RGB", (1600, 1410), "white"); dr = ImageDraw.Draw(sh)
    for t, d in enumerate(items[s:s + 12]):
        x, y = t % 4 * 400 + 4, t // 4 * 470; g = data.load_image(d["id"]); g.thumbnail((390, 280)); sh.paste(g, (x, y + 18))
        dr.text((x, y), f"#{s + t}", fill="red", font=f)
        lines = [l for k, c in enumerate([d["draft"], *(c for c, _ in d["caps"])]) for l in textwrap.wrap(f"{'0abcdef'[k]}) {c}", 56)]
        dr.text((x, y + 302), "\n".join(lines), fill="black", font=f)
    sh.save(dest / f"i{s // 12:02d}.jpg", quality=86)
print(len(items), sum(len(d["caps"]) for d in items))
