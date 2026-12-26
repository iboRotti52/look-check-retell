"""Words with an object inside: a skateboarder needs a skateboard, skiing needs skis. Check already knows whether the thing is there, but was never asked. CPU.
    python rider.py count      # doubts on Flickr8k validation, cocodev and cocofit; the human captions only as a rough look"""
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "")]
import one_repair as O  # noqa: E402
from lcr import cache, coco, config, data  # noqa: E402

WHO = dict(skateboard="skateboarder", snowboard="snowboarder", skis="skier", surfboard="surfer", motorcycle="motorcyclist", bicycle="bicyclist"); DO = dict(skateboard="skateboarding", snowboard="snowboarding", skis="skiing", surfboard="surfing", motorcycle="riding a motorcycle", bicycle="riding a bike")
INSIDE = {f: t for t, w in WHO.items() for f in (w, w + "s")} | {w: t for t, w in DO.items() if " " not in w} | dict(cyclist="bicycle", cyclists="bicycle", cycling="bicycle", bicycling="bicycle")
THINGS = tuple(dict.fromkeys(INSIDE.values())); REH = ROOT / "output/reh_exam2"


def belief(images):
    f = config.CACHE / f"learned/tag_{images}.npz"; z = np.load(f if f.exists() else REH / f"data/cache/learned/tag_{images}.npz"); names = list(map(str, z["names"])); B = O.Y.E.belief(); return {str(i): {t: B(float(v[names.index(t)])) for t in THINGS} for i, v in zip(z["ids"], z["logits"])}


def doubt(p, text):
    """(word, its thing, P, the other ridden thing that is there or None, its P); None without a doubt"""
    for w in O.C.words(text).split():
        if w in INSIDE and p[INSIDE[w]] < .5:
            r = max((t for t in THINGS if t != INSIDE[w]), key=p.get); return w, INSIDE[w], round(p[INSIDE[w]], 2), r if p[r] >= .5 else None, round(p[r], 2)


def say(text, word, rival):
    ws = O.C.words(text).split(); k = ws.index(word); new = DO[rival] if word.endswith("ing") else WHO[rival] + "s" * word.endswith("s"); ws[k] = new
    if k and ws[k - 1] in ("a", "an"):
        ws[k - 1] = "an" if new[0] in "aeio" else "a"
    return " ".join(ws)


if __name__ == "__main__":
    coco.register(); T = {}; TEXTS = sys.argv[1] == "texts"
    for s in ("B", "validation", "validation-git", "cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git", "cocofit0", "cocofit1", "cocofit2", "cocodev0-n1", "cocodev1-n1", "cocodev0-n2", "cocodev1-n2", "cocofit0-n1", "cocofit0-n2"):
        flickr = s[0] in "vB"; O.Y.OUT, O.Y.P = (REH / "explore/combined/out", REH / "data/cache/pipeline") if s[0] == "v" else (config.ROOT / "explore/combined/out", config.CACHE / "pipeline"); P = belief(s.split("-")[0]); raw = {r["id"]: r["draft"] for r in cache.load_json(O.Y.P / f"A_{s}_lcr4.json")}; D_ = cache.load_json(O.Y.OUT / f"sys_{s}.json") if (O.Y.OUT / f"sys_{s}.json").exists() else dict(spelt={}, doubted={}); K = set(D_["spelt"]) | set(D_["doubted"])
        n = sum(any(w in INSIDE for w in O.C.words(t).split()) for t in raw.values()); D = {i: d for i, t in raw.items() if (d := doubt(P[i], t))}; new = {i: d for i, d in D.items() if i not in K}; print(s, n, "captions with such a word,", len(D), "doubted,", len(new), "of them untouched so far,", sum(d[3] is not None for d in new.values()), "with another ridden thing there")
        T |= {f"{s}|{i}": dict(B0=O.C.words(raw[i]), LCR=say(raw[i], d[0], d[3])) for i, d in new.items() if d[3]}
        for i, d in list(new.items())[:0 if TEXTS else 9 if flickr else 3]:
            c = data.references(i) if flickr else coco.row(i)["captions"]; print("    ", d, "|", raw[i], "| people:", c[0][:90])
    if TEXTS:
        import judge_distinct as J
        import named
        u = {}
        for k, v in T.items():                                                  # the same picture with the same caption is judged once
            u.setdefault((k.split("|")[1], v["B0"]), (k, v))
        T = dict(u.values()); p = HERE / "rider_texts.json"; cache.save_json(T, p); [print(v["B0"], "=>", v["LCR"]) for v in T.values()]; get = named.fetch; named.fetch = lambda ids: get([i for i in ids if i.startswith("coco")]); J.make("final_rider", str(p), "B0", "LCR")
