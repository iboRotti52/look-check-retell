"""Second look: the same frozen detector on an enlarged crop around Look's box (docs/RETELL_S4_PROTOKOL.md, "İkinci bakış").

    python explore/second_look/second_look.py extract --stems A_cocofit0_lcr4 ...   # GPU -> data/cache/pipeline/<stem>_second.npz
    python explore/second_look/second_look.py extract --stems ... --large           # GPU -> <stem>_large.npz (whole image, OWLv2-large)
Per eligible claim: best logit of every vocabulary class over the crop's proposals, for Look's crop and an equal-size crop elsewhere.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lcr import cache, coco, config, data, subtract  # noqa: E402
from lcr.vocab import CLASSES  # noqa: E402

P, SCALE, MIN_SIDE, LARGE = config.CACHE / "pipeline", 2.0, 96, "google/owlv2-large-patch14-ensemble"


def crop_box(box, w, h):
    """Square pixel crop (x0, y0, x1, y1) around a normalised box, moved to stay inside the image; never larger than the image."""
    x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    side = min(max(SCALE * max(x1 - x0, y1 - y0), MIN_SIDE), max(w, h))
    sw, sh = min(side, w), min(side, h)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, b = min(max(cx - sw / 2, 0), w - sw), min(max(cy - sh / 2, 0), h - sh)
    return a, b, a + sw, b + sh


def control_box(crop, w, h, rng, n=64):
    """A crop of the same size where it overlaps Look's crop least (random draws, first best)."""
    sw, sh = crop[2] - crop[0], crop[3] - crop[1]
    xs, ys = rng.uniform(0, max(w - sw, 0), n), rng.uniform(0, max(h - sh, 0), n)
    inter = np.clip(np.minimum(xs + sw, crop[2]) - np.maximum(xs, crop[0]), 0, None) * np.clip(np.minimum(ys + sh, crop[3]) - np.maximum(ys, crop[1]), 0, None)
    j = int(inter.argmin())
    return (xs[j], ys[j], xs[j] + sw, ys[j] + sh), float(inter[j] / (sw * sh))


def claims_of(rows, sigs):
    return [(r["id"], c["cls"], c["rec_att"]["regions"][0]["box"]) for r in rows for c in r["claims"]
            if subtract.eligible(c, sigs[r["id"]]) and c["rec_att"].get("regions") and c["rec_att"]["regions"][0]["box"]]


def best_logits(prop, queries):
    lg = (prop["embeds"].astype(np.float32) @ queries.T + prop["shift"].astype(np.float32)[:, None]) * prop["scale"].astype(np.float32)[:, None]
    return lg.max(0).astype(np.float32)


def batches(items, bs, load):
    """Images decoded and cropped in threads: the GPU should not wait for JPEG decoding."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        for s in range(0, len(items), bs):
            yield items[s:s + bs], list(ex.map(load, items[s:s + bs]))


def extract(stem, large, bs):
    from lcr import check, pipeline
    out = P / f"{stem}_{'large' if large else 'second'}.npz"
    if out.exists():
        return
    rows, sigs = cache.load_json(P / f"{stem}.json"), cache.load_json(P / f"{stem}_capsig.json")
    todo = claims_of(rows, sigs)
    if large:
        config.OWL_NAME = LARGE
        det = check.Detector()
        q = det.text_embeddings(CLASSES)
        ids, got = sorted({i for i, _, _ in todo}), []
        for chunk, ims in batches(ids, max(bs // 4, 1), data.load_image):
            got += [best_logits(p, q) for p in det.proposals(ims)]
        np.savez_compressed(out, ids=np.array(ids), whole=np.array(got))
        print(stem, "large", len(ids), flush=True)
        return
    det, q = check.Detector(), pipeline.class_queries()
    rng, jobs, overlap = np.random.default_rng(config.SEED), [], np.zeros(len(todo), np.float32)
    for k, (i, _, box) in enumerate(todo):
        w, h = data.load_image(i).size
        a = crop_box(box, w, h); b, overlap[k] = control_box(a, w, h, rng)
        jobs += [(k, 0, i, a), (k, 1, i, b)]
    res = np.zeros((len(todo), 2, len(CLASSES)), np.float32)
    for chunk, ims in batches(jobs, bs, lambda j: data.load_image(j[2]).crop(tuple(int(round(v)) for v in j[3]))):
        for (k, v, _, _), p in zip(chunk, det.proposals(ims)):
            res[k, v] = best_logits(p, q)
    np.savez_compressed(out, ids=np.array([t[0] for t in todo]), cls=np.array([t[1] for t in todo]), look=res[:, 0], ctrl=res[:, 1], overlap=overlap)
    print(stem, "claims", len(todo), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["extract"]); ap.add_argument("--stems", nargs="+", required=True)
    ap.add_argument("--large", action="store_true"); ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args(); config.require_frozen(*a.stems); coco.register()
    for s in a.stems:
        extract(s, a.large, a.bs)
