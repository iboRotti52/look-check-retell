"""Blind contact sheets for a stratified audit of draft claims on B. The auditor sees image, caption and the word only.
Strata/weights go to audit_key.json and are read only by audit_score.py. The judge is Claude, NOT a human label."""
from common import *
import io, textwrap
from PIL import Image, ImageDraw, ImageFont
F = [f for f in flat() if f["act"] != "skip"]
def st(f):
    if f["act"] in ("replace", "remove"): return "s4_acted"
    if f["n"]: return "proxy_right"
    return "proxy_wrong_distrusted" if f["p"] is not None and f["p"] < .5 else "proxy_wrong_trusted"
rng = np.random.default_rng(2026); pool = {}
for f in F: pool.setdefault(st(f), []).append(f)
S = []
for k in sorted(pool):
    for j in rng.choice(len(pool[k]), 42, replace=False): S.append(dict(pool[k][j], stratum=k, N=len(pool[k]), m=42))
rng.shuffle(S)
json.dump(S, open(H / "audit_key.json", "w"), indent=1, default=float)
need = {int(f["id"].split("_")[1]) for f in S}; im = {}; base = 0
for fn in sorted(glob.glob(str(config.DATA / "flickr8k/data/train-*.parquet"))):
    for b in pq.ParquetFile(fn).iter_batches(64, columns=["image"]):
        for r in b.to_pylist():
            if base in need: im[base] = r["image"]["bytes"]
            base += 1
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
for s in range(0, len(S), 6):
    sh = Image.new("RGB", (1230, 860), "white"); d = ImageDraw.Draw(sh)
    for t, f in enumerate(S[s:s + 6]):
        x, y = (t % 3) * 410 + 5, (t // 3) * 430
        g = Image.open(io.BytesIO(im[int(f["id"].split("_")[1])])).convert("RGB"); g.thumbnail((400, 360)); sh.paste(g, (x, y + 62))
        d.text((x, y + 2), f"#{s+t}: {f['word'].upper()}", fill="red", font=font)
        d.text((x, y + 22), "\n".join(textwrap.wrap(row[f["id"]]["draft"], 54)[:2]), fill="black", font=font)
    sh.save(out / f"s{s//6:02d}.jpg", quality=85)
print({k: len(v) for k, v in pool.items()}, len(S))
