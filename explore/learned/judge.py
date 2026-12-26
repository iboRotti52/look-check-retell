"""Blind judging of draft / primary / cascade / retelling side by side (protocol, "Yeniden anlatma"). The judge is an AI and never opens key.json.

    python explore/learned/judge.py make TAG texts.json      # {image: {draft, primary, retold}} -> output/judge/TAG/{sheets,key.json}
    python explore/learned/judge.py score TAG                # reads labels.json: {"1": {"A": {"absent": 0/1, "broken": 0/1, "score": 1-5}, ...}}
"""
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "combined")]
import named as N  # noqa: E402
from lcr import cache, coco, config, data  # noqa: E402

ARMS, W, H = ("draft", "primary", "cascade", "retold"), 780, 800


def make(tag, path):
    coco.register(); out = config.ROOT / "output" / "judge" / tag; (out / "sheets").mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(4155); K = [dict(id=i.split("|")[-1], source=i.split("|")[0], **{a: v[a] for a in ARMS}) for i, v in sorted(cache.load_json(path).items()) if len({v[a] for a in ARMS}) > 1]
    K = [K[i] for i in rng.permutation(len(K))]; N.fetch([k["id"] for k in K]); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 25)
    for s in range(0, len(K), 4):
        sheet = Image.new("RGB", (2 * W, 2 * H), "white"); d = ImageDraw.Draw(sheet)
        for q, k in enumerate(K[s:s + 4]):
            k["letters"] = dict(zip("ABCD", [ARMS[j] for j in rng.permutation(4)])); im = data.load_image(k["id"]); im.thumbnail((W - 12, 490)); x, y = q % 2 * W, q // 2 * H; sheet.paste(im, (x + 6, y + 34)); d.text((x + 6, y + 4), f"#{s + q + 1}", "black", font)
            d.multiline_text((x + 6, y + 532), "\n".join(l for a, n in k["letters"].items() for l in textwrap.wrap(f"{a}: {k[n]}", 60)), "black", font, spacing=4)
        sheet.save(out / "sheets" / f"{s // 4 + 1:02d}.jpg", quality=88)
    cache.save_json(K, out / "key.json"); print(len(K), "captions", len(range(0, len(K), 4)), "sheets")


def tally(K, J):
    by = {a: [J[str(n + 1)][next(x for x, m in k["letters"].items() if m == a)] for n, k in enumerate(K)] for a in ARMS}; R = {a: dict(absent=sum(v["absent"] for v in q), broken=sum(v["broken"] for v in q), score=float(np.mean([v["score"] for v in q]))) for a, q in by.items()}
    for a, b in (("primary", "draft"), ("cascade", "draft"), ("cascade", "primary"), ("retold", "draft"), ("retold", "primary"), ("retold", "cascade")):
        d = [x["score"] - y["score"] for x, y in zip(by[a], by[b])]; R[f"{a} vs {b}"] = dict(better=sum(x > 0 for x in d), worse=sum(x < 0 for x in d), tie=sum(x == 0 for x in d), mean=round(float(np.mean(d)), 3), ci95=np.quantile(np.array(d)[np.random.default_rng(415).integers(0, len(d), (5000, len(d)))].mean(1), [.025, .975]).round(3).tolist())
    return R


def score(tag):
    out = config.ROOT / "output" / "judge" / tag; K, J = cache.load_json(out / "key.json"), cache.load_json(out / "labels.json"); assert set(J) == {str(n + 1) for n in range(len(K))}; R = tally(K, J); stuck = [n for n, k in enumerate(K) if k["primary"] == k["draft"]]; R["stuck"] = tally([K[n] for n in stuck], {str(m + 1): J[str(n + 1)] for m, n in enumerate(stuck)}); R["by source"] = {s: tally([K[n] for n in q], {str(m + 1): J[str(n + 1)] for m, n in enumerate(q)}) for s in sorted({k["source"] for k in K}) for q in [[n for n, k in enumerate(K) if k["source"] == s]]}; [print(k, v) for k, v in R.items()]; cache.save_json(R, HERE / f"judge_{tag}.json")


if __name__ == "__main__":
    dict(make=make, score=score)[sys.argv[1]](*sys.argv[2:])
