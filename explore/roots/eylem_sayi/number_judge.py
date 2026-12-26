"""Old and new caption of number edits in random order for an AI reader.   python number_judge.py make 60 | score | up 36 | score_up
up: only "two"/"three" raised, beam edits not in the first sample and n1."""
import sys
import textwrap

import numpy as np

import number as N
from sheets import SCRATCH
from lcr import cache, coco, data

if __name__ == "__main__":
    coco.register(); up = "up" in sys.argv[1]; D = SCRATCH / ("judge_up" if up else "judge"); tag = "_up" if up else ""
    if sys.argv[1] in ("make", "up"):
        import named
        from PIL import Image, ImageDraw, ImageFont
        E = N.chosen([t for t in cache.load_json(N.HERE / "number_edits.json") if t["source"] == "beam" or up], 3); r = np.random.default_rng(78 if up else 77); seen = {t["image"] for t in cache.load_json(SCRATCH / "judge/key.json")} if up else set(); E = [t for t in E if not up or t["image"] not in seen and not t["stated"][1] and t["stated"][0] in (2, 3) and t["best"] + 1 > t["stated"][0]]; print({s: sum(t["source"] == s for t in E) for s in ("beam", "n1")}); E = [E[k] for k in r.permutation(len(E))[:int(sys.argv[2])]]; flip = r.integers(0, 2, len(E)).tolist(); named.fetch([t["image"] for t in E]); (D / "sheets").mkdir(parents=True, exist_ok=True); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 21); w, h = 640, 640
        for s in range(0, len(E), 6):
            sheet = Image.new("RGB", (3 * w, 2 * h), "white"); d = ImageDraw.Draw(sheet)
            for q, (t, f) in enumerate(zip(E[s:s + 6], flip[s:s + 6])):
                im = data.load_image(t["image"]); im.thumbnail((w - 10, 480)); X, Y = q % 3 * w, q // 3 * h; sheet.paste(im, (X + 5, Y + 4)); a, b = (t["new"], t["old"]) if f else (t["old"], t["new"]); d.multiline_text((X + 5, Y + 488), f"#{s + q + 1} A: " + "\n".join(textwrap.wrap(a, 56)) + "\nB: " + "\n".join(textwrap.wrap(b, 58)), "black", font, spacing=2)
            sheet.save(D / "sheets" / f"{s // 6 + 1:02d}.jpg", quality=88)
        cache.save_json([dict(t, flip=f) for t, f in zip(E, flip)], D / "key.json"); print(len(E))
    else:
        E, L = cache.load_json(D / "key.json"), cache.load_json(N.HERE / f"number_judged{tag}.json"); G = {}
        for n, t in enumerate(E):
            v = L[str(n + 1)]; w = "tie" if v == "=" else "new" if (v == "A") == bool(t["flip"]) else "old"; o = N.allowed(t["stated"]); st = "plural" if len(o) == 3 else ("1", "2", "3", "many")[o[0]] if len(o) == 1 else "many"
            for k in ("all", t["source"], f"{st} -> {'1' if t['best'] == 0 else 'more'}", "person" if t["cls"] == "person" else "thing"):
                G.setdefault(k, dict(new=0, old=0, tie=0))[w] += 1
        [print(k, v) for k, v in G.items()]; cache.save_json(G, N.HERE / f"number_judge{tag}.json")
