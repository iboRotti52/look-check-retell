"""What the last step (number_word.py) changes in the stored rehearsals: how many captions, and that no object measure moves.   python number_effect.py coco | flickr   CPU"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "")]
import exam_judge as J  # noqa: E402
from lcr import cache, chair, coco, data, metrics  # noqa: E402

coco.register(); J.source(True); n = J.R.Y.C.words; M = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); bad = 0; both = ({}, {})
for s in (("cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git") if sys.argv[1] == "coco" else ("validation", "validation-git")):
    R = J.R.rows(s); a, b = R["no_number"], R["system"]; q = [i for i in a if n(a[i]) != n(b[i])]; bad += sum(sorted(M.mentions(x[i])) != sorted(M.mentions(y[i])) for x, y in ((a, b), (R["no_number"], R["system"])) for i in q); ref = {i: data.references(i) for i in a}; [d.update({f"{s}|{i}": (c[i], ref[i]) for i in a}) for d, c in zip(both, (a, b))]
    print(s, "changed", len(q), "of", len(a), "| every row:", {k: sum("three" in n(t) or "several" in n(t) for t in c.values()) for k, c in R.items() if k in ("system", "no_number", "pool", "words", "chain")}); [print("    ", n(a[i]), "=>", " ".join(n(b[i]).split()[:6])) for i in q[:5]]
    print("   CIDEr", [round(metrics.caption_scores(c, ref)["CIDEr"], 4) for c in (a, b)])
print("captions in which the named objects changed:", bad)
