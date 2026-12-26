"""Are the second eye's doubts right on pictures nobody looked at? (protocol, "İki göz kuralının görülmemiş fotoğraflarda sınavı")
    python fresh_doubt.py eye      the Flickr8k-taught eye on the 500 pictures (Mac GPU)
    python fresh_doubt.py sheets   numbered pictures with a word list -> output/judge/fresh_doubt{,_view}
    python fresh_doubt.py read"""
import collections
import json
import sys
import textwrap
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "explore/flickr/check", "")]
import home_eye as H  # noqa: E402
import one_repair as O  # noqa: E402
import thing_reader as X  # noqa: E402
from lcr import cache, chair, coco, config, data  # noqa: E402

TAG, J = HERE / "fresh_things.npz", ROOT / "output/judge/fresh_doubt"; coco.register()


def eye():
    import tagger as T
    import torch
    T.OUT = config.ROOT / "output/fresh_eye"; T.OUT.mkdir(parents=True, exist_ok=True); w = T.OUT / "tagger.pt"; w.exists() or w.symlink_to(config.CACHE / "learned/own/things.pt"); dev = config.device(); model, cls = T.load(dev); see = lambda ids: T.predict(model, torch.utils.data.DataLoader(T.Images(ids, data.load_image, model.vision.config.image_size), 8, num_workers=0), dev, mirror=True)
    old = np.load(ROOT / "output/reh_exam2/data/cache/learned/own/things/learned/tag_validation.npz"); q = list(map(str, old["ids"][:16])); print("same as on Colab: largest difference", np.abs(np.asarray(see(q)) - old["logits"][:16]).max().round(3), flush=True)
    ids = sorted(X.held()); np.savez_compressed(TAG, ids=np.array(ids), names=np.array(cls), logits=see(ids)); print(dev, len(ids), "pictures")


def claims():
    """[(image, object, group)] for the objects of the draft and the sampled captions that the first eye believes"""
    M = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); first, second, B = H.table(config.CACHE / "learned/tag_B.npz"), H.table(TAG), O.Y.E.belief(); w, b = cache.load_json(ROOT / "explore/learned/own_data_belief.json")["things"]; cons = cache.load_json(config.CACHE / "pipeline/A_B_look4_cons.json"); draft = {r["id"]: r["draft"] for r in cache.load_json(config.CACHE / "pipeline/A_B_lcr4.json")}; out = []
    for i in sorted(second):
        said = set(M.mentions(draft[i])) | {o for k, v in cons[i]["sample"].items() if v > 0 for o in M.mentions("a " + k)}
        for o in sorted(said - {"orange"}):
            p, q = B(first[i][o]), H.sig(w * second[i][o] + b)
            if p >= .5:
                out.append((i, o, "both" if q >= .5 else "together doubt" if H.odds(p) + H.odds(q) < 0 else "together believe", round(p, 3), round(q, 3), o in M.mentions(draft[i])))
    return out


def sheets():
    from PIL import Image, ImageDraw, ImageFont
    C = claims(); print(collections.Counter(c[2] for c in C), "in the draft", collections.Counter(c[2] for c in C if c[5])); by = collections.defaultdict(list); [by[c[0]].append(c) for c in C]; rng = np.random.default_rng(415); hot = sorted(i for i in by if any(c[2] != "both" for c in by[i])); rest = sorted(set(by) - set(hot)); I = hot + [rest[k] for k in rng.permutation(len(rest))[:len(hot) // 2]]; I = [I[k] for k in rng.permutation(len(I))]; W, G = 780, 640
    Q = [dict(id=i, claims=[by[i][k] for k in rng.permutation(len(by[i]))]) for i in I]; V = J.with_name("fresh_doubt_view"); (V / "sheets").mkdir(parents=True, exist_ok=True); J.mkdir(parents=True, exist_ok=True); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 27)
    for b in range(0, len(Q), 4):
        s = Image.new("RGB", (2 * W, 2 * G), "white"); d = ImageDraw.Draw(s)
        for k, q in enumerate(Q[b:b + 4]):
            x, y = k % 2 * W, k // 2 * G; im = data.load_image(q["id"]).convert("RGB"); im.thumbnail((W - 20, G - 130)); s.paste(im, (x + 10, y + 45)); d.text((x + 10, y + 8), f"#{b + k + 1}", "red", font); d.multiline_text((x + 10, y + G - 78), "\n".join(textwrap.wrap("   ".join(f"{chr(65 + n)}: {c[1]}" for n, c in enumerate(q["claims"])), 54)), "black", font)
        s.save(V / f"sheets/sheet_{b // 4 + 1:02d}.jpg", quality=88)
    cache.save_json(Q, J / "key.json"); (V / "RULES.md").write_text(RULES.replace("LAST", str(len(Q)))); print(len(Q), "pictures,", sum(len(q["claims"]) for q in Q), "words")


RULES = """You see sheets of numbered photographs. Under each photograph stands a list of words with letters. For every word answer one question from the photograph alone: is such a thing visible in the picture?

"yes": it is there, also if small, partly hidden or in the background. "no": it is not there (also if a similar thing is there: a jacket is no shirt, a truck is no car). "unclear": the picture does not settle it.
The words are object names in their everyday sense. "sports ball" is any ball used in a game; "person" is any human; "dining table" is any table at which people eat or on which things stand; "couch" is any sofa; "potted plant" is a plant in a pot.

There are LAST pictures. Save your answers as JSON to labels.json in this folder: {"1": {"A": "yes", "B": "no"}, ...} with every number and exactly the letters printed for it. Do not look for any other file; you have no other information about the words.
"""


def read():
    Q, L = cache.load_json(J / "key.json"), json.loads((J.with_name("fresh_doubt_view") / "labels.json").read_text()); A = collections.defaultdict(list)
    for m, q in enumerate(Q):
        assert set(L[str(m + 1)]) == {chr(65 + n) for n in range(len(q["claims"]))}, m
        [A[c[2]].append((L[str(m + 1)][chr(65 + n)], *c)) for n, c in enumerate(q["claims"])]
    R = {}
    for g, v in A.items():
        n = collections.Counter(x[0] for x in v); R[g] = r = dict(n=len(v), **n, wrong=round(n["no"] / len(v), 3)); print(g, r, "| in the draft", collections.Counter(x[0] for x in v if x[6]))
    a, b = R["together doubt"], R["together believe"]; R["gate"] = "too few" if min(a["n"], b["n"]) < 12 else bool(a["wrong"] >= .5 and a["wrong"] >= b["wrong"] + .2); print("GATE", R["gate"]); cache.save_json(R, HERE / "judged_fresh_doubt.json")


if __name__ == "__main__":
    dict(eye=eye, sheets=sheets, read=read)[sys.argv[1]]()
