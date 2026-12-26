"""The trained Retell ("two answers at one place", explore/flickr/retell/rt.py) against the present system (one_repair.py) on captions with a doubted object. CPU.
    python trained.py numbers | sheets"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "", "scripts")]
import one_repair as O  # noqa: E402
from lcr import cache, coco, config  # noqa: E402
from once import once  # noqa: E402

REH, RT, n, load = ROOT / "output/reh_exam", ROOT / "explore/flickr/retell/out", O.C.words, np.load; HOME = O.Y.OUT, O.Y.P; STEMS = ("cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git", "validation", "validation-git")


class Files:                                                                    # numpy; for Flickr8k the eyes' files lie in the rehearsal
    def __init__(self, at):
        self.load = lambda f: load(at(f))

    def __getattr__(self, k):
        return getattr(np, k)


def stem_rows(s):
    flickr = s.startswith("val"); O.Y.OUT, O.Y.P = (REH / "explore/combined/out", REH / "data/cache/pipeline") if flickr else HOME; O.np = Files(lambda f: REH / "data/cache/learned" / Path(f).name if flickr else f); O.VS.np = Files(lambda f: REH / "data/cache/learned/rival/doubted_validation.npz" if flickr else f)
    raw = {r["id"]: r["draft"] for r in cache.load_json(O.Y.P / f"A_{s}_lcr4.json")}; D = cache.load_json(O.Y.OUT / f"sys_{s}.json")["doubted"]; idf, E, T, out = cache.load_json(O.HERE / "say_idf.json"), O.Belief(s.split("-")[0]), cache.load_json(RT / f"two_{s}.json"), {}
    for i, v in D.items():
        ok, use, look = E.ok(i, raw[i]), E.use(i), v["edits"]["re_look"]; pool = v["pool"] | ({look: v["lp"][look]} if look else {}); now = O.choose(pool, ok, use, idf); q = T.get(i); t = n(q["text"]["trained"]) if q else None; own = bool(t and ok(t)); f = n(q["text"]["frozen"]) if q and "frozen" in q["text"] else None
        out[i] = dict(B0=n(raw[i]), LCR=n(once(now or raw[i])), trained=n(once(t if own else now or raw[i])), own=own, text=t, frozen_ok=bool(f and ok(f)), word=v["word"])
    return out


if __name__ == "__main__":
    coco.register(); A = {s: stem_rows(s) for s in STEMS}
    for s, q in A.items():
        have = [v for v in q.values() if v["text"]]; print(s, len(q), "doubted,", len(have), "with a trained text; passes every question: trained", sum(v["own"] for v in have), "frozen", sum(v["frozen_ok"] for v in have), "| differs from the system", sum(v["trained"] != v["LCR"] for v in q.values()), "| words", round(np.mean([len(v["LCR"].split()) for v in q.values()]), 1), "->", round(np.mean([len(v["trained"].split()) for v in q.values()]), 1))
    every = [v for q in A.values() for v in q.values()]; print("share of repairs in its own words", round(sum(v["own"] for v in every) / sum(v["trained"] != v["B0"] for v in every), 3))
    T = {f"{s}|{i}": {a: v[a] for a in ("B0", "LCR", "trained")} for s, q in A.items() for i, v in q.items() if v["LCR"] != v["trained"]}; k = sorted(T); [print(T[x]) for x in k[::max(len(k) // 8, 1)]]
    if sys.argv[1] == "sheets":
        import judge_distinct as J
        import named
        get = named.fetch; named.fetch = lambda ids: get([i for i in ids if i.startswith("coco")]); keep = [k[j] for j in sorted(np.random.default_rng(415).permutation(len(k))[:160])]; p = HERE / "trained_texts.json"; cache.save_json({x: T[x] for x in keep}, p); print(len(k), "differ,", len(keep), "printed"); J.make("final_trained", str(p), "B0", "LCR", "trained")
