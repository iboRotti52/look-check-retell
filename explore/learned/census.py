"""What is still wrong in a RANDOM final caption? (protocol, "Hata sayımı"): sheets with one caption per picture for an AI reader who lists every fault by kind. cocofit beam.

    python explore/learned/census.py make 120      # -> output/judge/census/{sheets,key.json}
    python explore/learned/census.py score         # labels.json: {"1": {"object": n, "person": n, "action": n, "attribute": n, "count": n, "broken": 0|1, "missing_main": 0|1, "score": 1-5, "note": ""}, ...} -> census.json
"""
import sys
import textwrap
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import eye_law as L  # noqa: E402
from lcr import cache, chair, coco, config, data  # noqa: E402

OUT = config.ROOT / "output/judge/census"


def make(n):
    from PIL import Image, ImageDraw, ImageFont
    import named
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); drafts, _, new, *_ = L.load("fit", "beam", metric); final = drafts | new; ids = [sorted(final)[k] for k in np.random.default_rng(2027).permutation(len(final))[:n]]; named.fetch(ids); (OUT / "sheets").mkdir(parents=True, exist_ok=True); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 25); W, H = 780, 660
    for s in range(0, n, 4):
        sheet = Image.new("RGB", (2 * W, 2 * H), "white"); d = ImageDraw.Draw(sheet)
        for q, i in enumerate(ids[s:s + 4]):
            im = data.load_image(i); im.thumbnail((W - 12, 520)); x, y = q % 2 * W, q // 2 * H; sheet.paste(im, (x + 6, y + 34)); d.text((x + 6, y + 4), f"#{s + q + 1}", "black", font); d.multiline_text((x + 6, y + 562), "\n".join(textwrap.wrap(final[i], 60)), "black", font, spacing=4)
        sheet.save(OUT / "sheets" / f"{s // 4 + 1:02d}.jpg", quality=88)
    cache.save_json([dict(id=i, caption=final[i], edited=i in new and new[i] != drafts[i]) for i in ids], OUT / "key.json"); print(n, "captions")


def score():
    K, J = cache.load_json(OUT / "key.json"), cache.load_json(OUT / "labels.json"); kinds = ("object", "person", "action", "attribute", "count", "broken", "missing_main"); R = {k: sum(J[str(n + 1)][k] > 0 for n in range(len(K))) for k in kinds}; R["any fault"] = sum(any(J[str(n + 1)][k] > 0 for k in kinds) for n in range(len(K))); R["score"] = float(np.mean([J[str(n + 1)]["score"] for n in range(len(K))])); R["n"] = len(K); print(R); cache.save_json(R, HERE / "census.json")
    [print(n + 1, {k: v for k, v in J[str(n + 1)].items() if v and k != "score"}, "|", k["caption"]) for n, k in enumerate(K) if any(J[str(n + 1)][x] for x in kinds)]


if __name__ == "__main__":
    coco.register(); make(int(sys.argv[2])) if sys.argv[1] == "make" else score()
