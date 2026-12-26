"""Did the captioner forget its words in the Flickr8k fine-tuning? The original BLIP decoder, the fine-tuned one and averages of the two weights on the same images. Mac, CPU, resumable; every call stops after about 50 s.

    python explore/roots/altyazici/forget.py encode            # image embeddings -> scratch
    python explore/roots/altyazici/forget.py write 0.5         # w: 0 = original, 1 = decoder_A (B0) -> captions_<w>.json
    python explore/roots/altyazici/forget.py score             # CPU -> forget.json
Images: a random 300 of cocofit (seed 415) and 40 more whose B0 draft holds a broken word.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(HERE), str(ROOT / "explore/learned"), str(ROOT / "explore/combined"), str(ROOT)]
from lcr import cache, chair, coco, config, data  # noqa: E402

TMP = Path("/private/tmp/claude-501/s/657790406388/scratchpad/altyazici"); EMB = TMP / "emb.f16.npy"; LIMIT = 50


def drafts():
    return {r["id"]: r["draft"] for k in range(3) for r in cache.load_json(config.CACHE / f"pipeline/A_cocofit{k}_lcr4.json")}


def images():
    import spelling
    D, words, r = drafts(), spelling.lexicon(), np.random.default_rng(415); ids = sorted(D); first = [ids[k] for k in r.permutation(len(ids))[:300]]; bad = [i for i in ids if i not in set(first) and spelling.broken(D[i], words) is not None]; return first, [bad[k] for k in r.permutation(len(bad))[:40]]


def encode():
    import torch
    import named
    from lcr.captioner import Captioner
    ids = sum(images(), []); named.fetch(ids); t0 = time.time(); m = np.lib.format.open_memmap(EMB, "r+" if EMB.exists() else "w+", np.float16, (len(ids), 577, 768)); cap = Captioner(); del cap.model.text_decoder; todo = [n for n in range(len(ids)) if not m[n, 0].any()]
    for s in range(0, len(todo), 8):
        if time.time() - t0 > LIMIT:
            break
        q = todo[s:s + 8]; m[q] = cap.encode_images([data.load_image(ids[n]) for n in q]).numpy().astype(np.float16)
    print("left", sum(not m[n, 0].any() for n in range(len(ids))))


def model(w):
    """Captioner with the decoder (1 - w) * original + w * decoder_A."""
    import torch
    from lcr.captioner import Captioner
    cap = Captioner(); del cap.model.vision_model; A = torch.load(config.CACHE / "ckpt/decoder_A.pt", map_location="cpu", mmap=True); own = cap.model.text_decoder.state_dict()
    with torch.no_grad():
        for k, v in own.items():
            if v.is_floating_point():
                v.lerp_(A[k].to(v.dtype), w)
    return cap


def write(w):
    import torch
    t0 = time.time(); ids, dst = sum(images(), []), HERE / f"captions_{w}.json"; C = cache.load_json(dst) if dst.exists() else {}; m = np.load(EMB, mmap_mode="r"); todo = [n for n, i in enumerate(ids) if i not in C]; cap = model(float(w)) if todo else None
    for s in range(0, len(todo), 8):
        if time.time() - t0 > LIMIT:
            break
        q = todo[s:s + 8]
        for n, t in zip(q, cap.decode(cap.generate(torch.from_numpy(np.array(m[q])).float()))):
            C[ids[n]] = t
    cache.save_json(C, dst); print(w, "left", len(ids) - len(C))


if __name__ == "__main__":
    coco.register(); dict(encode=encode, write=lambda: write(sys.argv[2]))[sys.argv[1]]()
