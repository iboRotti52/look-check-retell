"""Which believed caption fits the picture best? A second opinion on the whole sentence (actions, counts), protocol "Cümlenin tamamına bakmak".

    python explore/learned/sentence.py write fit      # GPU -> explore/combined/out/sentence_<split>.json {image: {caption: SigLIP 2 similarity}} for the pool and the edits of every doubted image
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(HERE.parents[1]), str(HERE.parents[1] / "scripts")]
import eye_law as L  # noqa: E402
from lcr import cache, coco, config, data  # noqa: E402

SOURCES = dict(fit=("beam", "n1", "n2"), dev=L.SOURCES)


def write(split):
    import torch
    from tagger import BACKBONE, REVISION
    from transformers import AutoModel, AutoProcessor
    config.require_frozen(*L.SHARDS[split]); T = {i: set(p) for i, p in cache.load_json(L.OUT / f"seeing_edits_{split}.json")["pool"].items()}
    for src in SOURCES[split]:
        for s in L.SHARDS[split]:
            for i, v in cache.load_json(L.OUT / f"eye_{s}{L.TAIL[src]}.json")["doubted"].items():
                T.setdefault(i, set()).update(t for t in (L.C.words(v["edits"][k] or "") for k in ("re_look", "cut")) if t)
    dev = config.device(); half = torch.float16 if dev.type == "cuda" else torch.float32; m, p = AutoModel.from_pretrained(BACKBONE, revision=REVISION, dtype=half).to(dev).eval(), AutoProcessor.from_pretrained(BACKBONE, revision=REVISION); unit = lambda x: x.float() / x.float().norm(dim=-1, keepdim=True); get = lambda o: getattr(o, "pooler_output", o); out = {}
    with torch.no_grad():
        for n, (i, t) in enumerate(sorted(T.items())):
            t = sorted(t); a = unit(get(m.get_image_features(pixel_values=p(images=[data.load_image(i)], return_tensors="pt")["pixel_values"].to(dev, half)))); b = unit(get(m.get_text_features(input_ids=p(text=t, padding="max_length", max_length=64, truncation=True, return_tensors="pt")["input_ids"].to(dev)))); out[i] = {x: round(float(v), 5) for x, v in zip(t, (b @ a.T)[:, 0])}
            if n % 100 == 0:
                print(n, "/", len(T), flush=True)
    cache.save_json(out, L.OUT / f"sentence_{split}.json"); print("done", len(out))


if __name__ == "__main__":
    coco.register(); write(sys.argv[2])
