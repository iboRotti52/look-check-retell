"""The demo figure of the report: three photographs of 2026 (Wikimedia Commons, CC BY-SA 4.0) with the stored output of the demo notebook (colab/demo_output/*.json) -> report/final/figures/demo.pdf.
Selected by hand after the captions were seen; not an evaluation. Photographs: output/demo_photos (sources in colab/demo_data/PHOTO_SOURCES.txt)."""
import json
import textwrap
from pathlib import Path

import matplotlib; matplotlib.use("Agg")  # noqa: E702
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PICK = ["bull_statue", "cattle_field", "sheep_fault"]
plt.rcParams.update({"font.family": "serif", "font.size": 6.6, "pdf.fonttype": 42})
fig, ax = plt.subplots(1, 3, figsize=(3.45, 1.84))
for k, (a, name) in enumerate(zip(ax, PICK)):
    r = json.loads((ROOT / f"colab/demo_output/{name}.json").read_text())
    im = Image.open(ROOT / f"output/demo_photos/{name}.jpg").convert("RGB"); im.thumbnail((640, 640)); W, H = im.size
    a.imshow(im); a.axis("off"); a.set_xlim(0, W); a.set_ylim(H, 0); a.set_anchor("S")
    x0, y0, x1, y1 = next(w["box"] for w in r["words"] if w["word"] == r["word"])
    a.add_patch(plt.Rectangle((x0 * W, y0 * H), (x1 - x0) * W, (y1 - y0) * H, fill=False, ec="#00c8ff", lw=1.3))
    y = .485
    for text, colour in ((textwrap.wrap("Draft: " + r["draft"], 21) + [f"Doubted: {r['word']}"], "#a02020"), (textwrap.wrap("LCR: " + r["final"], 21), "#105010")):
        fig.text(.004 + k * .335, y, "\n".join(text), va="top", color=colour, linespacing=1.18); y -= .0636 * len(text) + .015
    print(name, "|", r["draft"], "|", r["word"], "|", r["final"])
fig.subplots_adjust(left=.004, right=.996, top=.995, bottom=.505, wspace=.05)
(ROOT / "report/final/build").mkdir(exist_ok=True)
fig.savefig(ROOT / "report/final/build/demo.png", dpi=300); fig.savefig(ROOT / "report/final/figures/demo.pdf", dpi=300)
