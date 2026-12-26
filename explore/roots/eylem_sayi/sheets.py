"""Sheets for the exam: random final captions of cocofit with their claims; the source (beam / n1) is hidden. -> SCRATCH/key.json, sheets/

    python explore/roots/eylem_sayi/sheets.py 100
"""
import sys
import textwrap
from pathlib import Path

import numpy as np

import words as W
from lcr import cache, coco, config, data

SCRATCH = Path("/private/tmp/claude-501/s/657790406388/scratchpad/eylem_sayi")
HERE_JSON = Path(__file__).resolve().parent / "exam.json"


def claims(text, metric):
    ws = W.toks(text); out = [("action", a["word"], a["phrase"], None) for a in W.actions(text)] + [("relation", r["word"], r["phrase"], None) for r in W.relations(text)]
    C = W.counts(text, metric); out += [("count", v[2], v[2], c) for c, v in C.items()]; used = " ".join(v[2] for v in C.values()).split()
    for k, w in enumerate(ws):                                                     # numerals on nouns outside the 80 names
        if W.NUM.get(w, 0) > 1 and w not in used:
            out.append(("count", w, " ".join(ws[k:k + 4]), None))
    return out


if __name__ == "__main__":
    import named
    from PIL import Image, ImageDraw, ImageFont
    n = int(sys.argv[1]); coco.register(); old = {k["id"] for k in cache.load_json(config.ROOT / "output/judge/census/key.json")}; (SCRATCH / "sheets").mkdir(parents=True, exist_ok=True)
    B, m = W.finals("beam"); N, _ = W.finals("n1"); ids = [i for i in sorted(B) if i not in old]; r = np.random.default_rng(2031); pick = [ids[k] for k in r.permutation(len(ids))[:2 * n]]
    items = [dict(id=i, source="beam" if q < n else "n1", caption=(B if q < n else N)[i]) for q, i in enumerate(pick)]; items = [items[k] for k in r.permutation(2 * n)]
    for q, x in enumerate(items):
        x.update(n=q + 1, claims=claims(x["caption"], m))
    cache.save_json(items, SCRATCH / "key.json"); named.fetch(pick); print({k: sum(c[0] == k for x in items for c in x["claims"]) for k in ("action", "relation", "count")})
    big, small = (ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", s) for s in (22, 19)); w, h = 640, 640
    for s in range(0, 2 * n, 6):
        sheet = Image.new("RGB", (3 * w, 2 * h), "white"); d = ImageDraw.Draw(sheet)
        for q, x in enumerate(items[s:s + 6]):
            im = data.load_image(x["id"]); im.thumbnail((w - 10, 480)); X, Y = q % 3 * w, q // 3 * h; sheet.paste(im, (X + 5, Y + 4)); d.multiline_text((X + 5, Y + 488), f"#{x['n']} " + "\n".join(textwrap.wrap(x["caption"], 58)), "black", big, spacing=2)
            d.multiline_text((X + 5, Y + 545), "\n".join(textwrap.wrap("  ".join(f"[{j}{c[0][0]}] {c[2]}" for j, c in enumerate(x["claims"])), 72)), "blue", small, spacing=2)
        sheet.save(SCRATCH / "sheets" / f"{s // 6 + 1:02d}.jpg", quality=88)
