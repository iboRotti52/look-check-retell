"""Caption files of the draft, LCR and LCR2 on every doubted cocofit and dev image, for the blind judge. No labels are read. CPU."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import dev as V  # noqa: E402
from compare import apply, cascade  # noqa: E402
from lcr import cache, chair, coco, trust  # noqa: E402

coco.register(); gate, metric = cache.load_json(HERE / "gate.json"), chair.Chair.load(coco.ROOT / "chair_synonyms.txt")
out = {n: {} for n in ("B0", "LCR", "LCR2")}
for part, splits in (("fit", [f"cocofit{k}" for k in range(3)]), ("dev", list(V.SPLITS))):
    oof = {}
    for x in json.loads((HERE / "oof.json").read_text()) if part == "fit" else ():
        if x["p"] < .5 and (x["id"] not in oof or x["p"] < oof[x["id"]][1]):
            oof[x["id"]] = (x["cls"], x["p"])
    if part == "dev":
        oof = {x["id"]: (x["cls"], x["p"]) for x in json.loads((HERE / "dev_edits.json").read_text())}
    for s in splits:
        drafts, texts = {r["id"]: r["draft"] for r in cache.load_json(V.P / f"A_{s}_lcr4.json")}, V.texts_for(s)
        for i, d in drafts.items():
            t = texts.get((i, oof[i][0]), {}) if i in oof else None
            out["B0"][i] = d
            out["LCR"][i] = apply(d, oof[i][0], t.get("plus_look"), t.get("cut")) if t else d
            out["LCR2"][i] = cascade(d, oof[i][0], t) if t else d
folder = HERE / "out"
for n, c in out.items():
    (folder / f"judge_{n}.json").write_text(json.dumps(dict(system=n, captions=c)))
    print(n, "changed", sum(c[i] != out["B0"][i] for i in c), "of", len(c))
print("LCR2 differs from LCR on", sum(out["LCR"][i] != out["LCR2"][i] for i in out["LCR"]))
