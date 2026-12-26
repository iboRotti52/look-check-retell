"""Captions of another model as drafts for the unchanged system (docs/RETELL_S4_PROTOKOL.md, "Dış altyazıcı deneyi"). GPU.

    python explore/external/drafts.py --split cocodev0 cocodev1      # -> A_<split>-git_lcr4{,_capsig,_cons}.json
"""
import argparse
import runpy
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from lcr import cache, claims, coco, config, data, pipeline  # noqa: E402

P, MODEL = config.CACHE / "pipeline", "microsoft/git-base-coco"


def clean(text):
    """Lower-case words and one full stop, the form of our own drafts."""
    return " ".join(claims.words(text)) + " ."


@torch.no_grad()
def git(ids, dev, bs=32):
    from transformers import AutoModelForCausalLM, AutoProcessor
    proc, model, out = AutoProcessor.from_pretrained(MODEL), AutoModelForCausalLM.from_pretrained(MODEL).to(dev).eval(), {}
    with ThreadPoolExecutor(8) as ex:
        for s in range(0, len(ids), bs):
            part = ids[s:s + bs]; px = proc(images=list(ex.map(data.load_image, part)), return_tensors="pt")["pixel_values"].to(dev)
            got = proc.batch_decode(model.generate(pixel_values=px, num_beams=3, max_new_tokens=30), skip_special_tokens=True)
            out.update((i, clean(t)) for i, t in zip(part, got))
    return out


def main():
    from lcr.captioner import Captioner
    ap = argparse.ArgumentParser(); ap.add_argument("--split", nargs="+", required=True); a = ap.parse_args()
    config.require_frozen(*a.split); coco.register(); stems = []
    for split in a.split:
        stem = f"A_{split}-git_lcr4"; stems.append(stem)
        if (P / f"{stem}.json").exists():
            continue
        ids = data.ids(split); text = git(ids, config.device()); torch.cuda.empty_cache()
        cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt"))
        rows = [r for r, _ in pipeline.run_lcr(cap, ids, texts_by_id=text)]
        cache.save_json(rows, P / f"{stem}.json")
        if (P / f"A_{split}_lcr4_cons.json").exists():                       # samples belong to the image; only the old gate reads them
            shutil.copy(P / f"A_{split}_lcr4_cons.json", P / f"{stem}_cons.json")
        print(split, len(rows), [r["draft"] for r in rows[:3]], flush=True); del cap
    sys.argv = ["21", "--stems", *stems]
    runpy.run_path(str(ROOT / "scripts" / "21_caption_signals.py"), run_name="__main__")


if __name__ == "__main__":
    main()
