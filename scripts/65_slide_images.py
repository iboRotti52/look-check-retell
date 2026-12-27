"""Pictures of the talk, from stored development examples (Flickr8k validation); not for a public repository -> output/slides/img"""
import json
import sys
from pathlib import Path

import _common  # noqa: F401
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "explore/v3")]
import placed as P  # noqa: E402
from lcr import data  # noqa: E402

DEV = ROOT / "output/reh_exam2/output/witness"      # the main system on development pictures
O, V, R = ROOT / "output/slides/img", (S := P.S, setattr(S, "OUT", DEV / "chain_placed"), setattr(P.I, "OUT", DEV / "v2_placed"), S.merged("write"))[-1], dict(draft=S.load(S.OUT / "items.json")["validation"], chain=P.I.rows("validation")["union"]); O.mkdir(parents=True, exist_ok=True); M = {}
for i in ("validation_0740", "validation_0450", "validation_0286"):
    im = data.load_image(i).convert("RGB"); im = im.resize((im.width * 3, im.height * 3), Image.LANCZOS); im.save(O / f"{i}.jpg", quality=90); d = R["draft"][i]; v = V[f"{i}|{d}"]; b = im.copy()
    if v["box"]:
        x0, y0, x1, y1 = v["box"]; ImageDraw.Draw(b).rectangle([x0 * im.width, y0 * im.height, x1 * im.width, y1 * im.height], outline="#00a0e0", width=12); c = im.crop((int(x0 * im.width), int(y0 * im.height), int(x1 * im.width), int(y1 * im.height))); c.save(O / f"{i}_crop.jpg", quality=90); M[f"{i}_crop"] = c.size
    b.save(O / f"{i}_box.jpg", quality=90); M[i] = im.size; M[f"{i}_text"] = dict(draft=d, word=d.split()[v["at"]], final=R["chain"][i])
for i, x in (("validation_0740", .47), ("validation_0740_box", .47), ("validation_0450", .30)):            # exact shape of the half-slide picture; x: centre of the cut
    im = Image.open(O / f"{i}.jpg"); w = int(im.height * 6.133 / 7.5); l = int(min(max(x * im.width - w / 2, 0), im.width - w)); im.crop((l, 0, l + w, im.height)).save(O / f"{i}_tall.jpg", quality=92)
(O / "meta.json").write_text(json.dumps(M, indent=1)); print(M)
