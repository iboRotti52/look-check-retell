"""After a change that needs no GPU: all rows again from the stored parts of the rehearsal (output/reh_exam2), compared with what the machine wrote; COCO scored. CPU."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "", "scripts")]
import exam as X  # noqa: E402
import exam_judge as J  # noqa: E402
from lcr import coco  # noqa: E402

J.source(True); X.P = J.R.Y.P; import own_data  # noqa: E402

own_data.OUT = J.R.Y.OUT; coco.register(); n = J.R.Y.C.words
for name, splits, f in (("COCO ours", X.DEV, "lcr_exam_rehearsal"), ("Flickr8k ours", ["validation"], "lcr_exam_flickr_validation"), ("Flickr8k GIT", ["validation-git"], "lcr_exam_flickr_validation-git")):
    old = json.loads((X.P / f"{f}_captions.json").read_text())
    if name == "COCO ours":
        X.TRAINED = {}
    S = X.collect(splits); print(name, "rows", len(S))
    for a in S:
        if a in old:
            d = [i for i in S[a] if n(S[a][i]) != n(old[a][i])]; print("  ", a, "differs in", len(d)) if d or a == "LCR" else None
            if a == "LCR":
                [print("       ", old[a][i], "=>", S[a][i]) for i in d]
    if name == "COCO ours":
        R = X.coco_scores(S); [print("  ", a, R[a]["U"], R[a]["CHAIR_i"][0], R[a]["CIDEr"], R[a]["LCR_U_minus_this"]) for a in ("LCR", "LCR@words", "LCR@pool", "LCR@no_look", "LCR@chain")]
    else:
        from lcr import data, metrics
        r = {i: data.references(i) for i in S["B0"]}; print("   CIDEr", {a: round(metrics.caption_scores(S[a], r)["CIDEr"], 4) for a in ("B0", "LCR", "LCR@no_rider")})
