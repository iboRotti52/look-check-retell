"""Do the person and the rider question have something to say about captions that were told again? They were only asked where nothing was doubted.   python after_retell.py [sheets]  CPU, from the rehearsal's stored parts and cocofit"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "")]
import lcr_rows as L  # noqa: E402
from lcr import cache, coco, config, data  # noqa: E402

O, n = L.one_repair, L.Y.C.words; REH, HOME = ROOT / "output/reh_exam2", (L.Y.OUT, L.Y.P, config.CACHE); coco.register(); T = {}


def told(s):
    """{image: retold caption} of the doubted images; where no captions are stored for a word doubt, the image is left out"""
    raw = {r["id"]: r["draft"] for r in cache.load_json(L.Y.P / f"A_{s}_lcr4.json")}; K, D = O.doubts(s); own = cache.load_json(f) if (f := L.Y.OUT / f"own_{s}.json").exists() else {}; idf, E = cache.load_json(O.HERE / "say_idf.json"), O.Belief(s.split("-")[0]); out = {}
    for i in K:
        v = D.get(i); pool = v["pool"] if v else own.get(i)
        if pool:
            e = {v["edits"]["re_look"]: v["lp"][v["edits"]["re_look"]]} if v and v["edits"]["re_look"] else {}; out[i] = O.choose(pool | e, E.ok(i, raw[i]), E.use(i), idf) or raw[i]
    return raw, out, E


for s in ("cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git", "cocodev0-n1", "cocodev1-n1", "cocodev0-n2", "cocodev1-n2", "validation", "validation-git", "cocofit0", "cocofit1", "cocofit2", "cocofit0-n1", "cocofit0-n2"):
    L.Y.OUT, L.Y.P, config.CACHE = (REH / "explore/combined/out", REH / "data/cache/pipeline", REH / "data/cache") if not s.startswith("cocofit") else HOME
    raw, out, E = told(s); there = lambda i: {t: E.B(E.seen[i][t]) for t in L.rider_word.WHO}; new = L.rider_word.repair(L.person_word.repair(out, E.eye, set()), there, set()); q = {i: t for i, t in new.items() if n(t) != n(out[i])}; T |= {f"{s}|{i}": dict(B0=n(raw[i]), LCR=n(out[i]), asked=n(t)) for i, t in q.items()}; print(s, len(out), "told again,", len(q), "of them would be corrected")
u = {}
[u.setdefault((k.split("|")[1], v["LCR"]), (k, v)) for k, v in T.items()]; T = dict(u.values()); print(len(T))
for k, v in T.items():
    c = data.references(k.split("|")[1]) if k.startswith("val") else coco.row(k.split("|")[1])["captions"]; print("  ", v["LCR"], "=>", v["asked"], "| people:", re.sub(r"\s+", " ", c[0])[:70])
if len(sys.argv) > 1:
    import judge_distinct as J
    import named
    p = HERE / "after_retell_texts.json"; cache.save_json(T, p); get = named.fetch; named.fetch = lambda ids: get([i for i in ids if i.startswith("coco")]); J.make("final_after", str(p), "LCR", "asked")
