"""Blind judge of the new primary system on every caption the real clean gate edits (protocol, "Yeni birincil sistemin kör onayı").

    python explore/combined/primary_audit.py make | score      # output/judge/primary
"""
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import compare as C  # noqa: E402
import ladder as L  # noqa: E402
from lcr import cache, coco, config, data  # noqa: E402

OUT, NAMES = config.ROOT / "output" / "judge" / "primary", ("draft", "primary", "cem"); W, H = 700, 760


def items():
    out = []
    for split in ("fit", "dev", "git"):
        T, p = L.claims_and_p(split); drafts, texts = {}, {}
        for n in L.names(split):
            drafts.update({r["id"]: r["draft"] for r in cache.load_json(L.G.P / f"A_{n}_lcr4.json")})
            for f, get in ((C.E / "zoom" / "out" / f"zoom_{n}.json", lambda v: v["text"]), (HERE / "out" / f"zoomed_{n}.json", lambda v: v), (HERE / "out" / f"matched_{n}.json", lambda v: v)):
                for i, q in (cache.load_json(f) if f.exists() else {}).items():
                    for c, v in q.items():
                        texts.setdefault((i, c), {}).update(get(v))
        for i, j in C.worst(T, p).items():
            c = T[j]["cls"]; t = dict(draft=drafts[i], primary=C.cascade(drafts[i], c, texts[i, c], L.STEPS["untrained"]), cem=C.cascade(drafts[i], c, texts[i, c], L.STEPS["CEM+"]))
            if len({C.words(x) for x in t.values()}) > 1:
                out.append(dict(split=split, id=i, cls=c, right=bool(T[j]["right"]), **t))
    return out


def make():
    coco.register(); K = items(); rng = np.random.default_rng(4153); K = [K[i] for i in rng.permutation(len(K))]; (OUT / "sheets").mkdir(parents=True, exist_ok=True); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 25)
    for s in range(0, len(K), 4):
        sheet = Image.new("RGB", (2 * W, 2 * H), "white"); d = ImageDraw.Draw(sheet)
        for q, k in enumerate(K[s:s + 4]):
            k["letters"] = {a: NAMES[j] for a, j in zip("ABC", rng.permutation(3))}; im = data.load_image(k["id"]); im.thumbnail((W - 12, 500)); x, y = q % 2 * W, q // 2 * H
            sheet.paste(im, (x + 6, y + 34)); d.text((x + 6, y + 4), f"#{s + q + 1}", "black", font)
            d.multiline_text((x + 6, y + 542), "\n".join(l for a, n in k["letters"].items() for l in textwrap.wrap(f"{a}: {C.words(k[n])}", 54)), "black", font, spacing=5)
        sheet.save(OUT / "sheets" / f"{s // 4 + 1:02d}.jpg", quality=88)
    cache.save_json(K, OUT / "key.json"); print(len(K), "images", len(range(0, len(K), 4)), "sheets")


def score():
    K, J = cache.load_json(OUT / "key.json"), cache.load_json(OUT / "labels.json"); assert set(J) == {str(n + 1) for n in range(len(K))}; R = {}
    M = {n: np.array([[J[str(q + 1)][a][f] for f in ("absent", "broken", "rank")] for q, k in enumerate(K) for a, m in k["letters"].items() if m == n], float) for n in NAMES}
    for group in ("all", "fit", "dev", "git"):
        g = np.array([group in ("all", k["split"]) for k in K]); N = int(g.sum()); w = np.random.default_rng(415).multinomial(N, np.full(N, 1 / N), 5000) / N
        R[group] = dict(images=N, **{n: dict(absent=int(m[g, 0].sum()), broken=int(m[g, 1].sum())) for n, m in M.items()})
        for a, b in (("primary", "draft"), ("cem", "draft"), ("primary", "cem")):
            x, r = M[a][g, 0] - M[b][g, 0], M[a][g, 2] - M[b][g, 2]                  # rank 1 is best
            R[group][f"{a} - {b}"] = dict(absent=[float(x.mean()), *np.quantile(w @ x, [.025, .975]).round(3).tolist()], better=int((r < 0).sum()), worse=int((r > 0).sum()), tie=int((r == 0).sum()))
        print(group, *R[group].items(), sep="\n  ")
    d = R["all"]["primary - draft"]; R["confirmed"] = d["absent"][2] < 0 and d["better"] >= d["worse"]; print("confirmed:", R["confirmed"]); cache.save_json(R, HERE / "primary_audit.json")


if __name__ == "__main__":
    dict(make=make, score=score)[sys.argv[1]]()
