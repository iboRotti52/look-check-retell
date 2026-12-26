"""Blind judging in which every distinct caption of an image is printed once, so a repeated caption cannot give a system away.

    python explore/learned/judge_distinct.py make TAG texts.json arm1 arm2 ...      # only images whose last two arms differ; with four arms or more, any two but the first; TAG final...: any two; TAG all...: every image
    python explore/learned/judge_distinct.py score TAG                              # labels.json as in JUDGE.md, one entry per printed letter
"""
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "combined")]
from lcr import cache, coco, config, data  # noqa: E402

W, H = 780, 800


def assign(k, arms, rng):
    """{letter: caption} of the distinct captions in random order and {arm: letter}."""
    texts = list(dict.fromkeys(k[a] for a in arms)); texts = [texts[j] for j in rng.permutation(len(texts))]; at = {t: "ABCDEF"[n] for n, t in enumerate(texts)}; return {v: t for t, v in at.items()}, {a: at[k[a]] for a in arms}


def make(tag, path, *arms):
    import named as N
    coco.register(); out = config.ROOT / "output" / "judge" / tag
    if (out / "key.json").exists():                                             # labels and stored answers of an older round would be read as answers to the new sheets
        raise SystemExit(f"{out} exists: move it away or take another TAG")
    (out / "sheets").mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(4156); K = [dict(key=i, id=i.split("|")[-1], source=i.split("|")[0], **{a: v[a] for a in arms}) for i, v in sorted(cache.load_json(path).items()) if tag.startswith("all") or len({v[a] for a in (arms if tag.startswith("final") else arms[-2:] if len(arms) < 4 else arms[1:])}) > 1]
    K = [K[i] for i in rng.permutation(len(K))]; N.fetch([k["id"] for k in K]); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 25)
    for s in range(0, len(K), 4):
        sheet = Image.new("RGB", (2 * W, 2 * H), "white"); d = ImageDraw.Draw(sheet)
        for q, k in enumerate(K[s:s + 4]):
            k["printed"], k["letters"] = assign(k, arms, rng); im = data.load_image(k["id"]); im.thumbnail((W - 12, 490)); x, y = q % 2 * W, q // 2 * H; sheet.paste(im, (x + 6, y + 34)); d.text((x + 6, y + 4), f"#{s + q + 1}", "black", font)
            d.multiline_text((x + 6, y + 532), "\n".join(l for a, t in sorted(k["printed"].items()) for l in textwrap.wrap(f"{a}: {t}", 60)), "black", font, spacing=4)
        sheet.save(out / "sheets" / f"{s // 4 + 1:02d}.jpg", quality=88)
    cache.save_json(dict(arms=arms, items=K), out / "key.json"); print(len(K), "images", len(range(0, len(K), 4)), "sheets")


def tally(K, J, arms):
    by = {a: [J[str(n + 1)][k["letters"][a]] for n, k in enumerate(K)] for a in arms}; R = {a: dict(absent=sum(v["absent"] for v in q), broken=sum(v["broken"] for v in q), score=round(float(np.mean([v["score"] for v in q])), 2)) for a, q in by.items()}
    for i, a in enumerate(arms):
        for b in arms[:i]:
            d = np.array([x["score"] - y["score"] for x, y in zip(by[a], by[b])]); R[f"{a} vs {b}"] = dict(better=int((d > 0).sum()), worse=int((d < 0).sum()), tie=int((d == 0).sum()), mean=round(float(d.mean()), 3), ci95=np.quantile(d[np.random.default_rng(415).integers(0, len(d), (5000, len(d)))].mean(1), [.025, .975]).round(3).tolist())
    return R


def score(tag):
    out = config.ROOT / "output" / "judge" / tag; Q, J = cache.load_json(out / "key.json"), cache.load_json(out / "labels.json"); K = Q["items"]
    for n, k in enumerate(K):
        assert set(J[str(n + 1)]) == set(k["printed"]), n + 1
    R = tally(K, J, Q["arms"]); [print(k, v) for k, v in R.items()]; cache.save_json(R, HERE / f"judge_{tag}.json")


if __name__ == "__main__":
    dict(make=make, score=score)[sys.argv[1]](*sys.argv[2:])
