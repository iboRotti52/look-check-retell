"""The choice rule "say" on Flickr8k validation (protocol, "say karar turu geçti"). The files of the rehearsal lie in output/reh_exam; only the word eye of the doubted pictures is missing there.
    python flickr_say.py eye       # Mac GPU, about 110 pictures -> output/reh_exam/data/cache/learned/rival/doubted_validation.npz; first checks 6 cocodev pictures against the stored values
    python flickr_say.py texts     # CPU -> output/judge/ilk_ilkeler_flickr"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REH = ROOT / "output/reh_exam"; sys.path[:0] = [str(ROOT / "explore/roots/eylem_sayi"), str(ROOT / "explore/learned"), str(HERE), str(ROOT)]
from lcr import cache, coco, config, data  # noqa: E402

STEMS, DST = ("validation", "validation-git"), REH / "data/cache/learned/rival/doubted_validation.npz"


def eye():
    import torch

    import rivaleye as E
    coco.register(); E.install(); dev = config.device(); model, cls = E.T.load(dev); see = lambda ids: E.T.predict(model, torch.utils.data.DataLoader(E.T.Images(ids, data.load_image, model.vision.config.image_size), 4), dev, mirror=True)
    z = np.load(config.CACHE / "learned/rival/tag_cocodev0.npz"); at = {str(i): k for k, i in enumerate(z["ids"])}; here = []
    for i in list(cache.load_json(ROOT / "explore/combined/out/sys_cocodev0.json")["doubted"])[:6]:
        try:
            data.load_image(i); here.append(i)
        except Exception as e:  # noqa: BLE001
            print("no picture", i, type(e).__name__)
    p = lambda x: 1 / (1 + np.exp(-x.astype(np.float64))); print("largest difference in belief from the stored values,", len(here), "pictures:", float(np.abs(p(see(here)) - p(np.stack([z["logits"][at[i]] for i in here]))).max()) if here else None, flush=True)
    ids = sorted({i for s in STEMS for i in cache.load_json(REH / f"explore/combined/out/sys_{s}.json")["doubted"]}); s = see(ids); DST.parent.mkdir(parents=True, exist_ok=True); np.savez(DST, ids=np.array(ids), names=np.array(cls), logits=s); print(len(ids), "pictures ->", DST)


def texts():
    import judge_distinct as J
    import named
    import say as S
    named.fetch = lambda ids: None; Y = S.Y; Y.OUT, Y.P = REH / "explore/combined/out", REH / "data/cache/pipeline"; weight = cache.load_json(HERE / "say_idf.json"); load = np.load
    class Files:                                                                # numpy, but the eyes' files are read from the rehearsal
        def __init__(self, at):
            self.load = lambda f: load(at(f))

        def __getattr__(self, k):
            return getattr(np, k)
    S.np, S.VS.np = Files(lambda f: REH / "data/cache/learned" / Path(f).name), Files(lambda f: DST); T, n = {}, Y.C.words
    for s in STEMS:
        q = S.rows(s, weight); raw = {r["id"]: r["draft"] for r in cache.load_json(Y.P / f"A_{s}_lcr4.json")}; new = {i: t for i, t in q["say"].items() if n(t) != n(q["system"][i])}; print(s, len(new), "captions differ from the system"); T |= {f"{s}|{i}": dict(B0=n(raw[i]), LCR=n(q["system"][i]), say=n(t)) for i, t in new.items()}
    p = Y.OUT / "say_texts_flickr.json"; cache.save_json(T, p); J.make("ilk_ilkeler_flickr", str(p), "B0", "LCR", "say")


if __name__ == "__main__":
    dict(eye=eye, texts=texts)[sys.argv[1]]()
