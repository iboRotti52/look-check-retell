"""The example figure of the report: development pictures (Flickr8k validation) with the stored captions of the final system and Look's stored box -> report/final/figures/examples.pdf. Chosen by hand to show three repairs and one loss; the caption of the figure says so."""
import json
import sys
import textwrap
from pathlib import Path

import _common  # noqa: F401
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "explore/v2"), str(ROOT / "explore/learned")]
import infill as G  # noqa: E402
import witness_system as S  # noqa: E402
from lcr import data  # noqa: E402

PICK = sys.argv[1:] or ["validation_0740", "validation_0408", "validation_0600", "validation_0094"]; V, R = S.merged("write"), S.rows("validation"); R["chain"] = G.rows("validation")["union"]
plt.rcParams.update({"font.family": "serif", "font.size": 7.2, "pdf.fonttype": 42}); fig, ax = plt.subplots(1, len(PICK), figsize=(7.1, 2.35))
for k, (a, i) in enumerate(zip(ax, PICK)):
    im = data.load_image(i).convert("RGB"); d, c = R["draft"][i], R["chain"][i]; v = V[f"{i}|{d}"]; W, H = im.size; a.imshow(im); a.axis("off"); a.set_xlim(0, W); a.set_ylim(H, 0); word = d.split()[v["at"]] if v["at"] is not None else "-"
    if v["box"]:
        x0, y0, x1, y1 = v["box"]; a.add_patch(plt.Rectangle((x0 * W, y0 * H), (x1 - x0) * W, (y1 - y0) * H, fill=False, ec="#00c8ff", lw=1.6))
    t = lambda q: textwrap.wrap(q, 33); x = .004 + k * .25; y = .36
    for text, colour in ((t("Draft: " + d) + [f"Doubted: {word}"], "#a02020"), (t("LCR: " + c), "#105010")):
        fig.text(x, y, "\n".join(text), va="top", color=colour, linespacing=1.15); y -= .064 * len(text)
    print(i, "|", d, "|", word, "|", c)
fig.subplots_adjust(left=.005, right=.995, top=.99, bottom=.39, wspace=.04); o = ROOT / "report/final/figures/examples.pdf"; fig.savefig(o); fig.savefig(ROOT / "report/final/build/examples.png", dpi=130)
