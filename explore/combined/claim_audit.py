"""Blind visual audit of the claims COCO calls wrong, mixed with matched right ones (protocol, "Kör görsel denetim").

    python explore/combined/claim_audit.py make     # sheets + key in output/judge/claims
    python explore/combined/claim_audit.py score    # needs output/judge/claims/labels.json {"1": "yes|no|unsure", ...}
"""
import collections
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from lcr import cache, coco, config, data  # noqa: E402

OUT = config.ROOT / "output" / "judge" / "claims"; W, H = 640, 600


def pick():
    import final_gate as G
    G.SOURCES = ("",); T = G.load(); X = np.array([[t[f] for f in G.BASE] for t in T], float); y = np.array([t["right"] for t in T])
    ids, img = np.unique([t["id"] for t in T], return_inverse=True); p = np.zeros(len(y))
    for s in range(20):
        fold = np.random.default_rng(415 + s).integers(0, 5, len(ids))[img]
        for g in range(5):
            p[fold == g] += G.predict(G.fit(X[fold != g], y[fold != g], np.zeros((fold != g).sum(), int), [0]), X[fold == g]) / 20
    used, out = set(), []
    for j in np.flatnonzero(~y):
        k = min((k for k in np.flatnonzero(y) if T[k]["cls"] == T[j]["cls"] and k not in used), key=lambda k: abs(p[k] - p[j]), default=None)
        out.append(j); used |= {k} - {None}; out += [k] if k is not None else []
    out = [out[i] for i in np.random.default_rng(4151).permutation(len(out))]
    return [dict(n=n + 1, id=T[j]["id"], cls=T[j]["cls"], right=bool(y[j]), p=float(p[j])) for n, j in enumerate(out)]


def make():
    coco.register(); K = pick(); (OUT / "sheets").mkdir(parents=True, exist_ok=True); coco.IMAGES.mkdir(parents=True, exist_ok=True)

    def fetch(k):
        f = coco.IMAGES / coco.row(k["id"])["file"]
        if not f.exists():
            f.write_bytes(urllib.request.urlopen("http://images.cocodataset.org/val2014/" + f.name, timeout=60).read())
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(fetch, K))
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 30)
    for s in range(0, len(K), 6):
        sheet = Image.new("RGB", (3 * W, 2 * H), "white"); d = ImageDraw.Draw(sheet)
        for q, k in enumerate(K[s:s + 6]):
            im = data.load_image(k["id"]); im.thumbnail((W - 12, H - 56)); x, y = q % 3 * W, q // 3 * H
            sheet.paste(im, (x + 6, y + 48)); d.text((x + 8, y + 8), f"{k['n']}: {k['cls']}?", "black", font)
        sheet.save(OUT / "sheets" / f"{s // 6 + 1:02d}.jpg", quality=88)
    cache.save_json(K, OUT / "key.json"); print(len(K), "claims", sum(not k["right"] for k in K), "wrong by COCO;", len(range(0, len(K), 6)), "sheets")


def score():
    K, L = cache.load_json(OUT / "key.json"), cache.load_json(OUT / "labels.json"); assert set(L) == {str(k["n"]) for k in K}
    group = lambda k: "COCO right" if k["right"] else ("COCO wrong, caught" if k["p"] < .5 else "COCO wrong, missed")
    R = {g: dict(collections.Counter(L[str(k["n"])]["present"] for k in K if group(k) == g)) for g in sorted({group(k) for k in K})}
    for g, c in R.items():
        print(f"{g:20s}", c)
    for g in ("COCO wrong, missed", "COCO right"):
        print("\n" + g + ", judged absent:"); [print(f"  {k['p']:.2f} {k['cls']:10s} {L[str(k['n'])]['seen']}") for k in K if group(k) == g and L[str(k["n"])]["present"] == "no"]
    cache.save_json(R, HERE / "claim_audit.json")


if __name__ == "__main__":
    dict(make=make, score=score)[sys.argv[1]]()
