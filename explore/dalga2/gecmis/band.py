"""Claims by belief band on cocofit beam (this eye's calibration set) and cocodev, five captioners. -> band.json"""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path.insert(0, str(ROOT / "explore/genel/ilk_ilkeler"))
from pool import metric, norm, coco, cache, R, B, L as LD  # noqa: E402
J = lambda f: json.load(open(f)); P = J(ROOT / "explore/learned/eye_law_parameters.json"); inst = J(coco.ROOT / "instances_val2014.json"); name = {c["id"]: metric.node[c["name"]] for c in inst["categories"]}; box = {}
for a in inst["annotations"]: box.setdefault(a["image_id"], set()).add(name[a["category_id"]])
O = {}
def eye(s):
    if s not in O: z = np.load(LD / f"tag_{s}.npz"); O[s] = {str(i): dict(zip(map(str, z["names"]), map(float, x))) for i, x in zip(z["ids"], z["logits"])}
    return O[s]
OUT = {}
for tag, stems in dict(cocofit=["cocofit0", "cocofit1", "cocofit2"], ours=["cocodev0", "cocodev1"], git=["cocodev0-git", "cocodev1-git"], vitgpt2=["cocodev0-vitgpt2", "cocodev1-vitgpt2"], blipl=["cocodev0-blipl", "cocodev1-blipl"], blip2=["cocodev0-blip2", "cocodev1-blip2"]).items():
    C = {}
    for s in stems:
        W = R.Y.captions(s)["words"]; e = eye(s.split("-")[0])
        for i, t in W.items():
            q = coco.row(i); T = box.get(q["image_id"], set()) | {o for x in q["captions"] for o in metric.mentions(x)}
            for o in set(metric.mentions(norm(t))) - {"orange"}:
                p = B(e[i][o]); b = 0 if p < .5 else 1 if p < .6364 else 2 if p < .8 else 3; C.setdefault(b, Counter())["right" if o in T else "wrong"] += 1
    OUT[tag] = {("<.5", ".5-.636", ".636-.8", ">=.8")[b]: dict(v) for b, v in sorted(C.items())}; print(tag, OUT[tag])
json.dump(OUT, open(HERE / "band.json", "w"), indent=1)
