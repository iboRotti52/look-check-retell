"""Blind check that a repair is a repair (protocol, "Kör onarım denetimi"): draft, untrained and CEM+ captions under random letters.

    python explore/combined/repair_audit.py make | score      # output/judge/repairs; labels.json {"1": {"A": {"absent": bool, "broken": bool}, ..., "best": ["A"]}}
"""
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from lcr import cache, coco, config, data  # noqa: E402

OUT, NAMES = config.ROOT / "output" / "judge" / "repairs", ("draft", "untrained", "cem")


def make():
    coco.register(); K = cache.load_json(OUT.parent / "claims" / "key.json"); L = cache.load_json(OUT.parent / "claims" / "labels.json"); E = cache.load_json(HERE / "out" / "ladder_fit.json")
    todo = sorted({k["id"] for k in K if not k["right"] and L[str(k["n"])]["present"] == "no" and E.get(k["id"], {}).get("cls") == k["cls"]}); rng = np.random.default_rng(4152); todo = [todo[i] for i in rng.permutation(len(todo))]
    (OUT / "sheets").mkdir(parents=True, exist_ok=True); key = {}; W, H = 700, 760; font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 25)
    for s in range(0, len(todo), 4):
        sheet = Image.new("RGB", (2 * W, 2 * H), "white"); d = ImageDraw.Draw(sheet)
        for q, i in enumerate(todo[s:s + 4]):
            order = [NAMES[j] for j in rng.permutation(3)]; n = s + q + 1; key[n] = dict(id=i, **dict(zip("ABC", order)))
            im = data.load_image(i); im.thumbnail((W - 12, 500)); x, y = q % 2 * W, q // 2 * H; sheet.paste(im, (x + 6, y + 34)); d.text((x + 6, y + 4), f"#{n}", "black", font)
            lines = [l for a, name in zip("ABC", order) for l in textwrap.wrap(f"{a}: {E[i][name].rstrip(' .')}", 54)]
            d.multiline_text((x + 6, y + 542), "\n".join(lines), "black", font, spacing=5)
        sheet.save(OUT / "sheets" / f"{s // 4 + 1:02d}.jpg", quality=88)
    cache.save_json(key, OUT / "key.json"); print(len(todo), "images", len(range(0, len(todo), 4)), "sheets")


def score():
    K, L = cache.load_json(OUT / "key.json"), cache.load_json(OUT / "labels.json"); assert set(K) == set(L)
    M = {n: np.array([[L[i][a]["absent"], L[i][a]["broken"], a in L[i]["best"]] for i in K for a in "ABC" if K[i][a] == n], float) for n in NAMES}
    w = np.random.default_rng(415).multinomial(len(K), np.full(len(K), 1 / len(K)), 5000) / len(K); R = {n: dict(zip(("absent", "broken", "best"), map(int, m.sum(0)))) for n, m in M.items()}
    for b in ("untrained", "draft"):
        d = M["cem"][:, 0] - M[b][:, 0]; R[f"absent: cem - {b}"] = [float(d.mean()), *np.quantile(w @ d, [.025, .975]).round(3).tolist()]
    cache.save_json(dict(images=len(K), **R), HERE / "repair_audit.json"); print(len(K), "images"); [print(k, v) for k, v in R.items()]


if __name__ == "__main__":
    dict(make=make, score=score)[sys.argv[1]]()
