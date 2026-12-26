"""Is the broken word the model's or the decoding code's? The same decoder_A, the same images: beam search with the cache (as in the project), without it, greedy with and without it."""
import sys
import time

from forget import *


def main(n=24):
    import torch
    cap = model(1.); first, bad = images(); ids = first + bad; m = np.load(EMB, mmap_mode="r"); D = drafts(); t0 = time.time(); out = {}
    for i in bad[:n]:
        e = torch.from_numpy(np.array(m[[ids.index(i)]])).float(); out[i] = dict(stored=D[i], **{k: cap.decode(cap.generate(e, **kw))[0] for k, kw in dict(cache=dict(), no_cache=dict(use_cache=False), greedy=dict(num_beams=1), greedy_no_cache=dict(num_beams=1, use_cache=False)).items()}); print(i, *[f"\n   {k:16s}{v}" for k, v in out[i].items()], flush=True)
        if time.time() - t0 > 45:
            break
    cache.save_json(out, HERE / "bug.json")


if __name__ == "__main__":
    coco.register(); main()
