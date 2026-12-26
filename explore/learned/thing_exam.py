"""An exam for the third eye (protocol, "Üçüncü göz"): claims about things outside the 80 objects in final captions, read blind from the picture. CPU.

    python explore/learned/thing_exam.py make       # -> output/judge/things/{sheets, claims.json}, view folder without the captions' origin
    python explore/learned/thing_exam.py score      # labels.json {"1": "yes" | "no" | "unclear"} and the tags of thingeye.py -> thing_exam.json
"""
import sys
import textwrap

import numpy as np

import eye_system as Y
import thingeye as M
from lcr import cache, chair, claims, coco, config, data

OUT = config.ROOT / "output/judge/things"; STEMS = [("cocofit0", 80), ("cocofit1", 80), ("cocofit2", 80), ("cocofit0-n1", 60), ("cocofit0-n2", 60)]
SKIP = {"baseball", "tennis", "leather", "plaid", "bat", "double decker", "home plate", "watch", "football", "softball", "trunk"}      # sports, verbs, materials and words LVIS uses for something else
KIN = [("shirt", "t shirt", "jersey", "polo shirt", "tank top", "blouse", "sweatshirt"), ("jacket", "coat", "parka", "blazer", "vest", "suit", "sweater", "sweatshirt"), ("hat", "cap", "cowboy hat", "beanie", "helmet"), ("glass", "wineglass", "cup"), ("glasses", "sunglasses", "goggles"), ("pants", "trousers", "jean", "jeans"), ("shorts", "short pants", "swimsuit", "trunks"), ("sign", "street sign", "signboard"), ("pole", "flagpole", "streetlight", "telephone pole"), ("dress", "skirt", "costume"), ("plate", "paper plate", "platter", "saucer", "tray"), ("pan", "frying pan", "pot"), ("toy", "doll", "action figure"), ("shoe", "sandal", "boot", "ski boot")]


def lexicon(metric):
    """{caption phrase: names of the categories that may be meant}; a looser word is right if a closer kind is there."""
    names = cache.load_json(M.STORE / "names.json") if (M.STORE / "names.json").exists() else [n for n, _ in M.answers()["names"].values()]; syn = {}
    for n, s in M.answers()["names"].values():
        for x in s:
            if not metric.mentions(x) and n in names:
                syn.setdefault(x, set()).add(n)
    return {w: set().union(*[syn.get(k, set()) for g in KIN if w in g for k in g], syn[w]) for w in syn if w not in SKIP}


def head(raw, tags, j, n):
    """The phrase raw[j:j+n] names a thing of its own: no part of a compound ("glass vase", "home plate"), no measure ("a roll of"), and "in a pen" is no pen."""
    after, before = raw[j + n] if j + n < len(raw) else "", raw[j - 1] if j else ""; noun = lambda k: 0 <= k < len(raw) and tags[k].startswith("NN")
    return not noun(j + n) and not noun(j - 1) and after not in {"of", "s"} and raw[j + n - 1] not in {"trunks", "roll", "tank"} and not (raw[j] == "pen" and "in" in raw[max(0, j - 3):j]) and before not in {"half", "home"}


def things(text, metric, lex):
    import nltk
    ws = [metric.singular(w) for w in claims.words(text)]; raw, out, j = claims.words(text), {}, 0; tags = [t for _, t in nltk.pos_tag(raw)]
    while j < len(ws):
        for n in (3, 2, 1):
            for g in (" ".join(raw[j:j + n]), " ".join(ws[j:j + n])):
                if len(ws[j:j + n]) == n and g in lex and not metric.mentions(g) and not (g == "camera" and {"look", "looking", "looks", "off", "smiling", "posing"} & set(raw[max(0, j - 4):j])):      # "looking at the camera" is no camera in the picture
                    if head(raw, tags, j, n):
                        out.setdefault(g, (j, n))
                    break
            else:
                continue
            j += n - 1; break
        j += 1
    return out


def make():
    import named as N
    from PIL import Image, ImageDraw, ImageFont
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); lex, rng, Q = lexicon(metric), np.random.default_rng(415), []
    for s, n in STEMS:
        C = Y.captions(s)["system"]; q = [(i, w) for i, t in sorted(C.items()) for w in things(t, metric, lex)]; Q += [dict(stem=s, id=q[k][0], word=q[k][1], text=C[q[k][0]]) for k in rng.permutation(len(q))[:n]]; print(s, len(q), "claims")
    Q = [Q[k] for k in rng.permutation(len(Q))]; N.fetch(sorted({q["id"] for q in Q})); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 27); (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    for b in range(0, len(Q), 6):
        sheet = Image.new("RGB", (3 * 620, 2 * 640), "white"); d = ImageDraw.Draw(sheet)
        for k, q in enumerate(Q[b:b + 6]):
            im = data.load_image(q["id"]); im.thumbnail((608, 530)); x, y = k % 3 * 620, k // 3 * 640; sheet.paste(im, (x + 6, y + 6)); d.multiline_text((x + 6, y + 545), "\n".join(textwrap.wrap(f"#{b + k + 1}  {q['word'].upper()}  ({q['text']})", 44)[:3]), "black", font)
        sheet.save(OUT / "sheets" / f"{b // 6 + 1:02d}.jpg", quality=88)
    cache.save_json(Q, OUT / "claims.json"); print(len(Q), "claims")


def belief(eye, names, i, cats):
    return max((float(eye[i][names.index(c)]) for c in cats if c in names), default=np.nan)


def score():
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); lex, Q, L = lexicon(metric), cache.load_json(OUT / "claims.json"), cache.load_json(OUT / "labels.json"); eye = {}
    for k in range(3):
        z = np.load(M.STORE / f"tag_cocofit{k}.npz"); names = list(map(str, z["names"])); eye |= {str(i): 1 / (1 + np.exp(-x.astype(np.float64))) for i, x in zip(z["ids"], z["logits"])}
    r = [(belief(eye, names, q["id"], lex[q["word"]]), L[str(n + 1)] == "no", q) for n, q in enumerate(Q) if L[str(n + 1)] != "unclear" and q["word"] in things(q["text"], metric, lex)]; r = sorted([x for x in r if x[0] == x[0]], key=lambda x: x[0]); p, y = np.array([x[0] for x in r]), np.array([x[1] for x in r]); auc = lambda p, y: float(((p[y][:, None] < p[~y][None]).mean() + .5 * (p[y][:, None] == p[~y][None]).mean())); h = [np.random.default_rng([415, k]).integers(0, len(p), len(p)) for k in range(2000)]
    R = dict(n=len(r), wrong=int(y.sum()), auroc=round(auc(p, y), 3), ci95=np.quantile([auc(p[k], y[k]) for k in h if y[k].any()], [.025, .975]).round(3).tolist(), wrong_among_20_least=int(y[:20].sum()), below={str(t): [int((y & (p < t)).sum()), int((~y & (p < t)).sum())] for t in (.02, .05, .1, .2, .3, .5)}); R["passes"] = bool(R["wrong_among_20_least"] >= 12 and R["auroc"] >= .8); print(R); [print(round(a, 3), "WRONG" if b else "right", q["word"], "|", q["text"]) for a, b, q in r[:40]]; cache.save_json(R, config.ROOT / "explore/learned/thing_exam.json")


if __name__ == "__main__":
    coco.register(); dict(make=make, score=score)[sys.argv[1]]()
