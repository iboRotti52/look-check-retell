""""a man in a blue shirt": the largest habit of the captioner. Does it cost anything? CPU, cocofit beam drafts.

    python explore/roots/altyazici/clothes.py          # CIDEr with and without the phrase -> clothes.json; 24 random pictures -> scratch/clothes_<k>.jpg"""
import re

from forget import *

COL = "white|black|red|blue|green|brown|yellow|pink|orange|purple|gray|grey|tan"; THING = "shirt|jacket|dress|shorts|wetsuit|hat|suit|uniform|pants|tie|coat|sweater|outfit"
PART = rf"(?:a |an )?(?:{COL})(?: and (?:{COL}))? (?:{THING})"; RX = re.compile(rf" (?:in|wearing) {PART}(?: and {PART})*"); COLOUR = re.compile(rf"\b(?:{COL})(?: and (?:{COL}))? (?=[a-z])")


def main():
    import textwrap
    from PIL import Image, ImageDraw, ImageFont
    import named
    from lcr import metrics
    D = {i: t.lower().replace("t - shirt", "shirt") for i, t in drafts().items()}; H = {i: coco.row(i)["captions"] for i in D}; hit = [i for i in sorted(D) if RX.search(D[i])]; arms = {"draft": D, "no clothes phrase": {i: RX.sub("", t) for i, t in D.items()}, "no colour word": {i: COLOUR.sub("", t) for i, t in D.items()}}; R = {"with clothes phrase": len(hit), "n": len(D)}
    for n, C in arms.items():
        R[n] = {part: float(metrics.caption_scores({i: C[i] for i in ids}, {i: H[i] for i in ids})["CIDEr"]) for part, ids in (("all", list(D)), ("with phrase", hit))}
    print(R); print([(D[i], arms["no clothes phrase"][i]) for i in hit[:4]]); cache.save_json(R, HERE / "clothes.json"); ids = [hit[k] for k in np.random.default_rng(7).permutation(len(hit))[:24]]; named.fetch(ids); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 21); W, Hh = 480, 440
    for s in range(0, 24, 12):
        S = Image.new("RGB", (4 * W, 3 * Hh), "white"); d = ImageDraw.Draw(S)
        for q, i in enumerate(ids[s:s + 12]):
            im = data.load_image(i); im.thumbnail((W - 8, Hh - 90)); x, y = q % 4 * W, q // 4 * Hh; S.paste(im, (x + 4, y + 80)); d.multiline_text((x + 4, y + 2), "\n".join(textwrap.wrap(f"#{s + q + 1} {D[i]}", 44)[:3]), "black", font)
        S.save(TMP / f"clothes_{s // 12 + 1}.jpg", quality=85)


if __name__ == "__main__":
    coco.register(); main()
