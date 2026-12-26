"""Blind three-way audit on every B_cal image S4 contradicts: draft / LCR-G proposal (before re-check) / rule edit, shuffled."""
from ceilings import *
import io, textwrap
from PIL import Image, ImageDraw, ImageFont
g = J("retell_eval_B_cal_LCR-G_norecheck.json")["captions"]; ed = system(s4, "today"); rng = np.random.default_rng(7)
T = [i for i in cal if any(map(s4, F.get(i, [])))]; key = []
for i in T:
    o = {"draft": tok(row[i]["draft"]), "regen": tok(g[i]), "edit": tok(ed[i])}; u = sorted(set(o.values())); rng.shuffle(u)
    key.append(dict(id=i, shown=list(u), **{k: u.index(v) for k, v in o.items()}))
json.dump(key, open(H / "ab_key.json", "w"), indent=0)
need = {int(i.split("_")[1]) for i in T}; im = {}; base = 0
for fn in sorted(glob.glob(str(config.DATA / "flickr8k/data/train-*.parquet"))):
    for b in pq.ParquetFile(fn).iter_batches(64, columns=["image"]):
        for r in b.to_pylist():
            if base in need: im[base] = r["image"]["bytes"]
            base += 1
out = Path(sys.argv[1]); out.mkdir(exist_ok=True, parents=True); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
for s in range(0, len(key), 6):
    sh = Image.new("RGB", (1230, 920), "white"); d = ImageDraw.Draw(sh)
    for t, k in enumerate(key[s:s+6]):
        x, y = (t % 3) * 410 + 5, (t // 3) * 460; z = Image.open(io.BytesIO(im[int(k["id"].split("_")[1])])).convert("RGB"); z.thumbnail((400, 340)); sh.paste(z, (x, y + 115))
        d.text((x, y + 2), f"#{s+t}\n" + "\n".join("\n   ".join(textwrap.wrap(f"{'abc'[n]}) {c}", 58)) for n, c in enumerate(k["shown"])), fill="black", font=font)
    sh.save(out / f"t{s//6:02d}.jpg", quality=85)
print(len(key))
