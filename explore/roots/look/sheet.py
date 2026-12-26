"""Sheets: Look's first box red, the claimed object's human boxes green, the other human box blue. python sheet.py <name> <items.json> (id, title, look, own, other) -> scratch/<name>_k.jpg"""
import sys
import textwrap

from PIL import Image, ImageDraw, ImageFont

from base import *


def sheets(name, items, cols=3, rows=2, W=560, H=520):
    from named import fetch
    from lcr import data
    fetch([x["id"] for x in items]); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 19); out = []
    for s in range(0, len(items), cols * rows):
        S = Image.new("RGB", (cols * W, rows * H), "white"); d = ImageDraw.Draw(S)
        for q, x in enumerate(items[s:s + cols * rows]):
            im = data.load_image(x["id"]); im.thumbnail((W - 10, H - 110)); w, h = im.size; e = ImageDraw.Draw(im)
            for key, col, wd in (("own", "lime", 3), ("other", "deepskyblue", 3), ("look", "red", 4)):
                for b in x.get(key) or []:
                    e.rectangle([b[0] * w, b[1] * h, b[2] * w, b[3] * h], outline=col, width=wd)
            X, Y = q % cols * W, q // cols * H; S.paste(im, (X + 5, Y + 100)); d.multiline_text((X + 5, Y + 3), "\n".join(textwrap.wrap(f"#{s + q + 1} {x['title']}", 58)[:4]), "black", font)
        f = TMP / f"{name}_{s // (cols * rows) + 1:02d}.jpg"; S.save(f, quality=82); out.append(f)
    print(*out, sep="\n")
