"""Round 2 of the person question: Flickr8k validation, ours and GIT.   python person_flickr.py eye MINUTES (Mac GPU, resumes) | texts (CPU)"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import person as P  # noqa: E402
from lcr import cache, config, data  # noqa: E402

REH = P.ROOT / "output/reh_exam"; P.O.Y.OUT, P.O.Y.P = REH / "explore/combined/out", REH / "data/cache/pipeline"; EYE, S = REH / "data/cache/learned/rival/doubted_validation.npz", ("validation", "validation-git")
drafts = {s: {r["id"]: r["draft"] for r in cache.load_json(P.O.Y.P / f"A_{s}_lcr4.json")} for s in S}


def names_one(t):
    return sum(w in P.FORMS for w in P.O.C.words(t).split()) == 1 and not {"people", "men", "women", "boys", "girls", "children", "couple", "person", "child", "group"} & set(P.O.C.words(t).split())


if __name__ == "__main__":
    z = np.load(EYE); have = list(map(str, z["ids"])); want = sorted({i for s in S for i, t in drafts[s].items() if names_one(t) and i not in P.O.doubts(s)[0]}); todo = [i for i in want if i not in set(have)]
    if sys.argv[1] == "eye":
        import torch

        import rivaleye as E
        t0 = time.time(); E.install(); dev = config.device(); model, cls = E.T.load(dev); assert list(cls) == list(map(str, z["names"])); logits = z["logits"]; print(len(want), "pictures,", len(todo), "to do", flush=True)
        for k in range(0, len(todo), 60):
            if time.time() - t0 > 60 * float(sys.argv[2]):
                break
            part = todo[k:k + 60]; s = E.T.predict(model, torch.utils.data.DataLoader(E.T.Images(part, data.load_image, model.vision.config.image_size), 6), dev, mirror=True); have += part; logits = np.vstack([logits, s]); np.savez(EYE.with_suffix(".part.npz"), ids=np.array(have), names=z["names"], logits=logits); EYE.with_suffix(".part.npz").rename(EYE); print(len([i for i in want if i in set(have)]), "of", len(want), round(time.time() - t0), "s", flush=True)
    else:
        import judge_distinct as J
        import named
        assert not todo, f"{len(todo)} pictures without the word eye"
        named.fetch = lambda ids: None; load = np.load; P.O.VS.np = type("Files", (), dict(load=staticmethod(lambda f: load(EYE)), __getattr__=lambda self, k: getattr(np, k)))(); eye = P.O.VS.Eye("validation"); T = {}
        for s in S:
            K, _ = P.O.doubts(s); q = {f"{s}|{i}": dict(B0=P.O.C.words(t), LCR=P.say(t, d[0], d[2])) for i, t in drafts[s].items() if i not in K and (d := P.doubt(eye, i, t))}; print(s, len(q)); T |= q
        p = HERE / "person_texts_flickr.json"; cache.save_json(T, p); [print(v["B0"], "=>", v["LCR"]) for v in list(T.values())[::8]]; J.make("final_person_flickr", str(p), "B0", "LCR")
