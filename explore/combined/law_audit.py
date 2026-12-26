"""Do higher-error drafts really look better after correction? Blind A/B judge on n1 and n2 of BLIP dev (protocol, "Kuralın göz denetimi").

    python explore/combined/law_audit.py make | score      # output/judge/law
"""
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import compare as C  # noqa: E402
import law  # noqa: E402
import ladder as L  # noqa: E402
import named as N  # noqa: E402
from lcr import cache, chair, coco, config, data  # noqa: E402

OUT, W, H = config.ROOT / "output" / "judge" / "law", 700, 700


def make():
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); gate = cache.load_json(HERE / "gate_clean.json"); X = cache.load_json(HERE / "out" / "law_dev.json"); K = []
    for src in ("n1", "n2"):
        T, p, rows = law.doubts(src, metric, gate)
        for i, j in C.worst(T, p).items():
            d, c = rows[i]["draft"], T[j]["cls"]; new = C.cascade(d, c, X[f"{src}|{i}|{c}"], L.STEPS["untrained"])
            if C.words(new) != C.words(d):
                K.append(dict(source=src, id=i, cls=c, right=bool(T[j]["right"]), draft=C.words(d), primary=C.words(new)))
    rng = np.random.default_rng(4154); K = [K[i] for i in rng.permutation(len(K))]; N.fetch([k["id"] for k in K]); (OUT / "sheets").mkdir(parents=True, exist_ok=True); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 25)
    for s in range(0, len(K), 4):
        sheet = Image.new("RGB", (2 * W, 2 * H), "white"); d = ImageDraw.Draw(sheet)
        for q, k in enumerate(K[s:s + 4]):
            k["letters"] = dict(zip("AB", ("draft", "primary") if rng.random() < .5 else ("primary", "draft"))); im = data.load_image(k["id"]); im.thumbnail((W - 12, 500)); x, y = q % 2 * W, q // 2 * H
            sheet.paste(im, (x + 6, y + 34)); d.text((x + 6, y + 4), f"#{s + q + 1}", "black", font)
            d.multiline_text((x + 6, y + 542), "\n".join(l for a, n in k["letters"].items() for l in textwrap.wrap(f"{a}: {k[n]}", 54)), "black", font, spacing=5)
        sheet.save(OUT / "sheets" / f"{s // 4 + 1:02d}.jpg", quality=88)
    cache.save_json(K, OUT / "key.json"); print(len(K), "captions", {s: sum(k["source"] == s for k in K) for s in ("n1", "n2")}, len(range(0, len(K), 4)), "sheets")


def score():
    K, J = cache.load_json(OUT / "key.json"), cache.load_json(OUT / "labels.json"); assert set(J) == {str(n + 1) for n in range(len(K))}; R = {}
    for src in ("n1", "n2"):
        rows = [(J[str(n + 1)], k) for n, k in enumerate(K) if k["source"] == src]; get = lambda j, k, who, f: j[next(a for a, m in k["letters"].items() if m == who)][f]
        M = {w: np.array([[get(j, k, w, "absent"), get(j, k, w, "broken")] for j, k in rows], float) for w in ("draft", "primary")}; pref = [k["letters"].get(j["better"], "tie") for j, k in rows]
        d = M["primary"][:, 0] - M["draft"][:, 0]; b = np.random.default_rng(415).integers(0, len(d), (5000, len(d))); good, bad = pref.count("primary"), pref.count("draft")
        R[src] = dict(captions=len(rows), absent=[int(M[w][:, 0].sum()) for w in ("draft", "primary")], broken=[int(M[w][:, 1].sum()) for w in ("draft", "primary")], absent_difference=[float(d.mean()), *np.quantile(d[b].mean(1), [.025, .975]).round(3).tolist()],
                      better=good, worse=bad, tie=pref.count("tie"), net_per_100_images=100 * (good - bad) / 2000); R[src]["confirmed"] = R[src]["absent_difference"][2] < 0 and good > bad; print(src, R[src])
    R["direction"] = R["n2"]["net_per_100_images"] > R["n1"]["net_per_100_images"]; print("grows with the error rate:", R["direction"]); cache.save_json(R, HERE / "law_audit.json")


if __name__ == "__main__":
    dict(make=make, score=score)[sys.argv[1]]()
