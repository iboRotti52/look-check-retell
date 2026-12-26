"""The word eye (rival/tagger.pt) looks at every person alone.   python explore/learned/person_eye.py --stems B B-git      GPU, after one_person.py --shares -> explore/combined/out/persons_eye.npz
rows: "<image>#<k>" for person k of one_person.people(), logits of all the eye's words"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT / "explore/roots/eylem_sayi"), str(HERE), str(ROOT)]
import one_person as O  # noqa: E402
from lcr import cache, coco, config, data  # noqa: E402

if __name__ == "__main__":
    import rivaleye
    import tagger as T
    import torch
    ap = argparse.ArgumentParser(); ap.add_argument("--stems", nargs="+"); ap.add_argument("--boxes", default="train"); a = ap.parse_args(); config.require_frozen(*(s.split("-")[0] for s in a.stems)); coco.register(); B = O.people(a.boxes); ids = sorted({i for s in a.stems for i in cache.load_json(O.VS.Y.OUT / f"shares_{s}.json")}); keys = [f"{i}#{k}" for i in ids for k in range(len(B[i]))]
    load = lambda key: O.cut(data.load_image(key.split("#")[0]).convert("RGB"), B[key.split("#")[0]][int(key.split("#")[1])]); rivaleye.install(); dev = config.device(); model, cls = T.load(dev); x = T.predict(model, torch.utils.data.DataLoader(T.Images(keys, load, model.vision.config.image_size), 24, num_workers=8 if dev.type == "cuda" else 0), dev, mirror=True); np.savez_compressed(O.VS.Y.OUT / "persons_eye.npz", ids=np.array(keys), names=np.array(cls), logits=x.astype(np.float32)); print(len(keys), "persons looked at")
