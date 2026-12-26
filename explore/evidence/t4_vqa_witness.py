"""T4: the second witness. Independent BLIP-VQA answers 'is there <word> in the picture?' for every non-person claim of a record file.
Same model, question and yes/no normalisation as `vqa_word` in scripts/31_check_vlm_signals.py. Nothing is fitted.

    python explore/evidence/t4_vqa_witness.py --stem A_cocofit0_lcr4    # after scripts/55_coco_chair.py records --split fit
    python explore/evidence/t4_vqa_witness.py --stem A_B_lcr4 --limit 200 --check     # must reproduce the cached B values
Writes data/cache/pipeline/<stem>_vqaword.json: {image id: {class: P(yes)}}.
"""
import argparse, importlib, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from lcr import cache, coco, config, data
ap = argparse.ArgumentParser(); ap.add_argument("--stem", required=True); ap.add_argument("--limit", type=int); ap.add_argument("--check", action="store_true")
a = ap.parse_args()
config.require_frozen(a.stem)                       # test data only after the freeze
split = a.stem.split("_")[1].split("-")[0]      # cocofit0-n1: other drafts of the cocofit0 images
if coco.is_coco(split):
    pass
    coco.register()
P = config.CACHE / "pipeline"; vlm = importlib.import_module("31_check_vlm_signals").VLM(config.device()); out = {}
rows = cache.load_json(P / f"{a.stem}.json")[:a.limit]
for n, r in enumerate(rows):
    cl = [c for c in r["claims"] if c["kind"] != "person"]
    if cl:
        p = vlm.vqa(data.load_image(r["id"]), [f"is there {c['word']} in the picture?" for c in cl])
        out[r["id"]] = {c["cls"]: float(x) for c, x in zip(cl, p)}
    if n % 100 == 0: print(n, "/", len(rows), flush=True)
if a.check:
    old = cache.load_json(P / "A_B_look4_vlm.json")
    d = [abs(x - next(c["vqa_word"] for c in old[i]["claims"] if c["cls"] == k)) for i, z in out.items() if i in old for k, x in z.items()]
    print("claims", len(d), "max abs difference from the cached values", max(d))
else:
    cache.save_json(out, P / f"{a.stem}_vqaword.json"); print("written", len(out), "images")
