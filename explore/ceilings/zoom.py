"""Enlarged originals for chosen items: zoom.py <round> <out.jpg> item[:x0,y0,x1,y1 in 0-1] ...  Prints nothing from the key."""
import glob, io, json, sys
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
R = Path(__file__).resolve().parents[2]; K = {k["item"]: k["id"] for k in json.load(open(R / f"output/judge/{sys.argv[1]}/key.json"))["key"]}
Q = [(a.split(":")[0], [float(v) for v in a.split(":")[1].split(",")] if ":" in a else [0, 0, 1, 1]) for a in sys.argv[3:]]
need = {int(K[i].split("_")[1]): i for i, _ in Q}; im = {}; base = 0
for f in sorted(glob.glob(str(R / "data/flickr8k/data/train-*.parquet"))):
    for b in pq.ParquetFile(f).iter_batches(64, columns=["image"]):
        if any(base <= n < base + len(b) for n in need):
            for j, x in enumerate(b.to_pylist()):
                if base + j in need: im[need[base + j]] = Image.open(io.BytesIO(x["image"]["bytes"])).convert("RGB")
        base += len(b)
S = Image.new("RGB", (1500, 500 * ((len(Q) + 2) // 3)), "white"); d = ImageDraw.Draw(S)
for n, (i, c) in enumerate(Q):
    g = im[i]; w, h = g.size; g = g.crop((int(c[0]*w), int(c[1]*h), int(c[2]*w), int(c[3]*h))); s = min(490 / g.width, 480 / g.height); g = g.resize((int(g.width*s), int(g.height*s)), 3)
    S.paste(g, (n % 3 * 500, n // 3 * 500 + 16)); d.text((n % 3 * 500 + 4, n // 3 * 500), i, fill="red")
S.save(sys.argv[2], quality=88)
