"""Are the wrong words that Check believes really wrong? Blind look at the picture, mixed with believed right words (protocol, "Yanlışlar nerede kalıyor?").

    python explore/combined/missed_audit.py make | score      # output/judge/missed
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE.parent / "evidence")]
import gatekeeper as K  # noqa: E402
import law  # noqa: E402
from human_gate import coco_object  # noqa: E402
from lcr import cache, chair, coco, config, data  # noqa: E402

OUT, W, H = config.ROOT / "output" / "judge" / "missed", 700, 640


def make():
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); T, p, rows = law.doubts("beam", metric, K.gate()); row = [dict(id=t["id"], word=coco_object(rows[t["id"]]["draft"], dict(cls=t["cls"]), metric), right=bool(t["right"]), p=float(p[j])) for j, t in enumerate(T) if p[j] >= .5]
    wrong = [r for r in row if not r["right"]]; pool = [r for r in row if r["right"]]; rng = np.random.default_rng(4157); twin = []
    for r in wrong:                                                       # a believed right word of the same object, else of the closest P
        same = [q for q in pool if q["word"] == r["word"] and q not in twin] or [q for q in pool if q not in twin]; twin.append(min(same, key=lambda q: abs(q["p"] - r["p"])))
    A = wrong + twin; A = [A[i] for i in rng.permutation(len(A))]; law.N.fetch([a["id"] for a in A]); (OUT / "sheets").mkdir(parents=True, exist_ok=True); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
    for s in range(0, len(A), 4):
        sheet = Image.new("RGB", (2 * W, 2 * H), "white"); d = ImageDraw.Draw(sheet)
        for q, a in enumerate(A[s:s + 4]):
            im = data.load_image(a["id"]); im.thumbnail((W - 12, H - 60)); x, y = q % 2 * W, q // 2 * H; sheet.paste(im, (x + 6, y + 48)); d.text((x + 6, y + 8), f"#{s + q + 1}   {a['word']}", "black", font)
        sheet.save(OUT / "sheets" / f"{s // 4 + 1:02d}.jpg", quality=90)
    cache.save_json(A, OUT / "key.json"); print(len(A), "claims,", len(wrong), "that COCO calls wrong,", len(range(0, len(A), 4)), "sheets")


def score():
    A, J = cache.load_json(OUT / "key.json"), cache.load_json(OUT / "labels.json"); assert set(J) == {str(n + 1) for n in range(len(A))}; R = {}
    for name, w in (("COCO wrong", False), ("COCO right", True)):
        v = [J[str(n + 1)] for n, a in enumerate(A) if a["right"] == w]; R[name] = {k: v.count(k) for k in ("yes", "no", "unsure")}; print(name, R[name])
    [print("  ", J[str(n + 1)], a["word"], round(a["p"], 2)) for n, a in enumerate(A) if not a["right"]]; cache.save_json(R, HERE / "missed_audit.json")


if __name__ == "__main__":
    dict(make=make, score=score)[sys.argv[1]]()
