"""Contact sheets of the faulty final captions in which Check doubted nothing (Flickr8k validation, development) for a look by eye.   -> output/unnoticed/*.jpg"""
import runpy
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; g = runpy.run_path(str(HERE / "flagged.py")); from PIL import Image, ImageDraw, ImageFont  # noqa: E402
sys.path[:0] = [str(ROOT)]; from lcr import data  # noqa: E402
n, S, raw, bad, doubts = (g[k] for k in ("n", "S", "raw", "bad", "doubts")); I = [i for i in sorted(bad) if n(S[i]) == n(raw[i]) and not doubts(i)[0] and not doubts(i)[1]]; out = ROOT / "output/unnoticed"; out.mkdir(exist_ok=True); W, H = 500, 460; font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 19); print(len(I))
for b in range(0, len(I), 12):
    s = Image.new("RGB", (4 * W, 3 * H), "white"); d = ImageDraw.Draw(s)
    for k, i in enumerate(I[b:b + 12]):
        x, y = k % 4 * W, k // 4 * H; im = data.load_image(i).convert("RGB"); im.thumbnail((W - 16, H - 90)); s.paste(im, (x + 8, y + 26)); d.text((x + 8, y + 2), f"{i[-4:]} {','.join(sorted(bad[i]))}", "red", font); d.multiline_text((x + 8, y + H - 60), "\n".join(textwrap.wrap(n(S[i]), 54)), "black", font)
    s.save(out / f"{b // 12 + 1}.jpg", quality=85)
