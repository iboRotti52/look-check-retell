"""Blind reading sheets: is the colour in the draft true of the thing it names? B drafts, coloured garments/dogs, pictures with several people (or several dogs). -> tmp/read/sheets, tmp/read/key.json"""
import json, pickle, sys, textwrap
from count import *
from PIL import Image, ImageDraw, ImageFont
D = [d for d in pickle.load(open(HERE / "tmp/items.pkl", "rb"))["B"]]
import nltk
multi = lambda d: d["people"] >= 2 if kindof(d["kind"]) == "wear" else (d["draft"].count("dog") + 2 * d["draft"].count("dogs") >= 2)
M = [d for d in D if multi(d)]; print(len(D), "coloured;", len(M), "with several bearers", {k: sum(kindof(d["kind"]) == k for d in M) for k in ("wear", "dog")})
rng = np.random.default_rng(415); wear = [d for d in M if kindof(d["kind"]) == "wear"]; pick = [wear[i] for i in rng.permutation(len(wear))[:160]]
O = HERE / "tmp/read"; (O / "sheets").mkdir(parents=True, exist_ok=True); F = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
for s in range(0, len(pick), 4):
    S = Image.new("RGB", (1200, 1160), "white"); dr = ImageDraw.Draw(S)
    for k, d in enumerate(pick[s:s + 4]):
        x, y = (k % 2) * 600, (k // 2) * 580; im = data.load_image(d["id"]); im.thumbnail((590, 460)); S.paste(im, (x + 5, y + 5)); ws = claims.words(d["draft"]); ph = " ".join(ws[d["ci"]:d["j"] + 1])
        dr.text((x + 8, y + 470), "\n".join(textwrap.wrap(f"#{s + k + 1}  {d['draft']}", 58)), fill="black", font=F); dr.text((x + 8, y + 545), f"PHRASE: {ph}", fill="red", font=F)
    S.save(O / "sheets" / f"{s // 4 + 1:02d}.jpg", quality=88)
json.dump(pick, open(O / "key.json", "w"))
