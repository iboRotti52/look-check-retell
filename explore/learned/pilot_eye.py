"""The seeing Check on human labels that have nothing to do with COCO: the team's Flickr8k pilot (annotation/pilot_b, one annotator).

    python explore/learned/pilot_eye.py match    # cards -> images by the sequence of nouns, unique matches only (the key file is not in the repository)
    python explore/learned/pilot_eye.py run      # small: the eye on those images -> pilot_eye.json
Only nouns that name a COCO object and got a clear label count.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(HERE.parent / "second_look"), str(ROOT), str(ROOT / "scripts")]
from lcr import cache, chair, coco, config, data, pilot  # noqa: E402

OUT = config.CACHE / "learned/pilot_eye.json"                            # which picture belongs to a card stays out of the repository


def match():
    cards = {}
    for r in csv.DictReader(open(ROOT / "annotation/pilot_b/labels_pilot_b_Zeynep.csv")):
        cards.setdefault(r["item"], []).append(r)
    by = {}
    for r in cache.load_json(config.CACHE / "pipeline/A_B_lcr4.json"):
        by.setdefault(tuple(w for w in NOUNS(r["draft"])), []).append((r["id"], r["draft"]))
    done = {k: v for k, v in cards.items() if any(x["label"] for x in v)}; hit = {k: by.get(tuple(x["word"] for x in sorted(v, key=lambda x: int(x["noun_index"]))), []) for k, v in done.items()}; one = {k: v[0] for k, v in hit.items() if len(v) == 1}; print(len(done), "labelled cards,", len(one), "matched to one draft,", sum(len(v) > 1 for v in hit.values()), "ambiguous,", sum(not v for v in hit.values()), "without a match")
    cache.save_json([dict(item=k, id=i, draft=d, nouns=[dict(word=x["word"], cls=x["cls"], label=x["label"], error=x["error_type"], true=x["true_name"]) for x in sorted(cards[k], key=lambda x: int(x["noun_index"]))]) for k, (i, d) in one.items()], OUT)


def run():
    import torch
    import tagger
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); Q = cache.load_json(OUT); dev = config.device(); model, names = tagger.load(dev); logits = tagger.predict(model, torch.utils.data.DataLoader(tagger.Images([q["id"] for q in Q], data.load_image, model.vision.config.image_size), 16), dev, mirror=True); g = cache.load_json(HERE / "seeing_belief.json"); T = []
    for q, s in zip(Q, logits):
        for x in q["nouns"]:
            o = metric.mentions(x["word"])
            if len(o) == 1 and o[0] != "orange" and x["label"] in ("correct", "incorrect"):
                v = float(s[names.index(o[0])]); T.append(dict(id=q["id"], draft=q["draft"], word=x["word"], obj=o[0], right=x["label"] == "correct", error=x["error"], true=x["true"], see=v, p=float(1 / (1 + np.exp(-(g["w"] * v + g["b"]))))))
    from train import auroc
    y, v = np.array([t["right"] for t in T]), np.array([t["see"] for t in T]); f = lambda T: dict(claims=len(T), wrong=sum(not t["right"] for t in T), doubted_wrong=sum(not t["right"] and t["p"] < .5 for t in T), doubted_right=sum(t["right"] and t["p"] < .5 for t in T))
    R = dict(images=len(Q), all=f(T), person=f([t for t in T if t["obj"] == "person"]), other=f([t for t in T if t["obj"] != "person"]), auroc=float(auroc(v, y))); print(R); cache.save_json(R, HERE / "pilot_eye.json")
    [print("  ", "right" if t["right"] else "WRONG", t["error"], t["true"], "|", t["word"], round(t["p"], 2), "|", t["draft"]) for t in sorted(T, key=lambda t: t["p"]) if t["right"] == (t["p"] < .5) or not t["right"]]


if __name__ == "__main__":
    import ast, nltk
    from lcr import claims
    coco.register(); tree = ast.parse((ROOT / "scripts/07_make_annotation.py").read_text()); part = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "nouns" or isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "NOT_OBJECTS"]; env = dict(claims=claims, nltk=nltk); exec(compile(ast.Module(part, []), "cards", "exec"), env)      # the page's own function; the script itself runs on import
    NOUNS = lambda t: [x["word"] for x in env["nouns"](t)]; dict(match=match, run=run)[sys.argv[1]]()
