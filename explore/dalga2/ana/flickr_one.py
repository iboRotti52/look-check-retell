"""The short design ("one doubt, one repair", explore/dalga2/bastan) on Flickr8k validation, from the files of the rehearsal in output/reh_exam.
    python flickr_one.py need            # how many pictures lack captions
    python flickr_one.py draw MINUTES    # Mac GPU, resumes -> output/reh_exam/explore/combined/out/own_validation.json
    python flickr_one.py eye MINUTES     # word eye on the pictures doubted for a word or an action -> doubted_validation.npz is extended
    python flickr_one.py texts           # CPU -> output/judge/bastan_flickr"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REH = ROOT / "output/reh_exam"; sys.path[:0] = [str(ROOT / d) for d in ("explore/dalga2/bastan", "explore/genel/ilk_ilkeler", "explore/roots/eylem_sayi", "explore/learned", "explore/combined", "explore/zoom", "explore/second_look", "explore/evidence", "", "scripts")]
from lcr import cache, config, data  # noqa: E402

STEMS, OUT, EYE = ("validation", "validation-git"), REH / "explore/combined/out", REH / "data/cache/learned/rival/doubted_validation.npz"
part = lambda s, k: cache.load_json(OUT / f"{k}_{s}.json")


def need():
    """pictures doubted for a word or an action only: no stored captions of our captioner"""
    have = {i for s in STEMS for i in part(s, "sys")["doubted"]}; want = {i for s in STEMS for i in (*part(s, "sys")["spelt"], *part(s, "verb"))}; return sorted(want - have), sorted(want | have)


def draw(minutes):
    import pools as P
    t0, dst = time.time(), OUT / "own_validation.json"; out = cache.load_json(dst) if dst.exists() else {}; own = {r["id"]: r["draft"] for r in cache.load_json(REH / "data/cache/pipeline/A_validation_lcr4.json")}; cap = P.load(); print("on", cap.dev, flush=True)
    for i in need()[0]:
        if i not in out and time.time() - t0 < 60 * minutes:
            out[i] = P.draw(cap, i, own[i])
    cache.save_json(out, dst); print(len(out), "of", len(need()[0]), round(time.time() - t0), "s")


def eye(minutes):
    import torch

    import rivaleye as E
    z = np.load(EYE); have = list(map(str, z["ids"])); ids = [i for i in need()[1] if i not in have][:int(minutes * 30)]; E.install(); dev = config.device(); model, cls = E.T.load(dev); assert list(cls) == list(map(str, z["names"]))
    s = E.T.predict(model, torch.utils.data.DataLoader(E.T.Images(ids, data.load_image, model.vision.config.image_size), 4), dev, mirror=True); np.savez(EYE, ids=np.array(have + ids), names=z["names"], logits=np.vstack([z["logits"], s])); print(len(have) + len(ids), "of", len(need()[1]))


def texts():
    import judge_distinct as J
    import named
    import simple as M
    from lcr import chair, coco
    load = np.load

    class Files:                                                                # numpy, but the eyes' files are read from the rehearsal
        def __init__(self, at):
            self.load = lambda f: load(at(f))

        def __getattr__(self, k):
            return getattr(np, k)
    named.fetch = lambda ids: None; Y = M.Y; Y.OUT, Y.P = OUT, REH / "data/cache/pipeline"; M.np = Files(lambda f: REH / "data/cache/learned" / Path(f).name); M.VS.np = Files(lambda f: EYE); n, T, own = Y.C.words, {}, part("validation", "own")
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); a = cache.load_json(M.S.HERE / "say_idf.json"), metric, Y.E.belief(), M.spelling.lexicon()
    for s in STEMS:
        pool = {i: v["pool"] for i, v in part(s, "sys")["doubted"].items()} | {i: v["pool"] for t in STEMS for i, v in part(t, "sys")["doubted"].items()} | own; K = M.kinds(s); raw = {r["id"]: r["draft"] for r in cache.load_json(Y.P / f"A_{s}_lcr4.json")}; now = M.S.R.rows(s)["system"]; new, none = M.one(s, *a, pool, look="re_look")
        q = {i for i in K if n(new[i]) != n(now[i])}; T |= {f"{'GIT' if '-' in s else 'beam'}:{K[i][0]}|{i}": dict(B0=n(raw[i]), LCR=n(now[i]), one_look=n(new[i])) for i in q}; print(s, len(K), "doubted,", len(q), "differ from the system,", len(none), "without a believed candidate; same outside:", all(n(new[i]) == n(now[i]) for i in raw if i not in K))
    p = OUT / "one_texts_flickr.json"; cache.save_json(T, p); by = {}
    for k in T:
        by[k.split("|")[0]] = by.get(k.split("|")[0], 0) + 1
    print(by); J.make("bastan_flickr", str(p), "B0", "LCR", "one_look")


if __name__ == "__main__":
    if sys.argv[1] == "need":
        a, b = need(); print(len(a), "without captions,", len(b), "pictures in all,", {s: (len(part(s, "sys")["spelt"]), len(part(s, "sys")["doubted"]), len(part(s, "verb"))) for s in STEMS}, "(word, object, action)")
    elif sys.argv[1] in ("draw", "eye"):
        dict(draw=draw, eye=eye)[sys.argv[1]](float(sys.argv[2]))
    else:
        texts()
