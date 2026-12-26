"""Look-Check-Retell in full: CEM+ is told which word to doubt and also sees Look's box enlarged (protocol, "Tam birleşim"). GPU.

    python explore/combined/zoomed.py --split cocofit0 cocofit1 cocofit2
Writes explore/combined/out/zoomed_<split>.json = {image: {class: {"plus_look", "plus_ctrl", "plus_det", "re_look", "re_ctrl", "cut": text}}}. Draft locked up to the
doubted phrase, evidence as in explore/cem/per_claim.py, image tokens = full image + crop. ctrl: an equal-size crop elsewhere.
"""
import argparse
import runpy
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent; E = HERE.parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "scripts"), str(E / "zoom"), str(E / "cem"), str(E / "evidence")]
from human_gate import coco_object  # noqa: E402
from per_claim import doubt_one, finish, locked  # noqa: E402
from zoom import boxes, crop, encode, square  # noqa: E402
from lcr import cache, chair, coco, config, data, evidence, pipeline, retell, subtract  # noqa: E402

P, OUT, VIEWS, MARGIN = config.CACHE / "pipeline", HERE / "out", ("look", "ctrl", "det"), 1.2


def main():
    from lcr.captioner import Captioner
    from lcr.region_evidence import RegionChecker
    ap = argparse.ArgumentParser(); ap.add_argument("--name", default="ours_cemplus_lcr4"); ap.add_argument("--split", nargs="+", required=True)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    config.require_frozen(*a.split); coco.register(); OUT.mkdir(exist_ok=True)
    train = runpy.run_path(str(config.ROOT / "scripts" / "06_train_retell.py"), run_name="retell_train")
    metric, th = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), pipeline.thresholds()
    cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt"))
    path = retell.RetellPathway(cap.model).to(cap.dev).install(cap.model.text_decoder)
    retell.load_pathway_state(path, torch.load(config.CACHE / "ckpt" / f"retell_{a.name}_A.pt", map_location=cap.dev)).eval()
    for split in a.split:
        dst = OUT / f"zoomed_{split}.json"
        if dst.exists():
            continue
        side = f"A_{split}_lcr4"
        rows, sig = cache.load_json(P / f"A_{split}_lcr4.json"), cache.load_json(P / f"{side}_capsig.json")
        bank, out, by_len = train["Bank"](rows, RegionChecker.load().queries), {r["id"]: {} for r in rows}, {}
        jobs = [(r, j, c) for r in rows for j, c in enumerate(r["claims"]) if subtract.eligible(c, sig[r["id"]]) and c["rec_att"].get("regions")
                and coco_object(r["draft"], c, metric)][:a.limit or None]
        for r, j, c in jobs:
            ids = [cap.bos, *cap.tok(" ".join(locked(r["draft"], c["cls"])).replace("tshirt", "t - shirt"), add_special_tokens=False)["input_ids"]]
            by_len.setdefault(len(ids), []).append((r, j, c, ids))
        path.set_evidence(None)
        for r, _, c in jobs:                                          # the fallback: LCR-S's cut, worded by the frozen captioner
            emb = bank.embeds([r["id"]], cap.dev)[0]
            out[r["id"]].setdefault(c["cls"], {})["cut"] = subtract.subtract(r["draft"], c["cls"], lambda t: subtract.fluency(cap, emb, t))
        n = 0
        for q in by_len.values():
            for s in range(0, len(q), a.bs):
                part = q[s:s + a.bs]; full = bank.embeds([r["id"] for r, *_ in part], cap.dev); ims = [data.load_image(r["id"]) for r, *_ in part]
                bx = [boxes(r, c, im.size, MARGIN)[0] for (r, _, c, _), im in zip(part, ims)]; feats = []
                for r, j, c, _ in part:
                    prop, scores = bank.prop_scores(r["id"])
                    feats.append(evidence.features(r, "ours", th, prop, scores, override=doubt_one(evidence.records_for(r, "ours", th), j))[0])
                for v in VIEWS:
                    z = encode(cap, [crop(im, square(b.get(v, b["look"]), im.size, MARGIN)) for im, b in zip(ims, bx)])
                    path.set_evidence(retell.collate(feats).to(cap.dev))
                    for (r, _, c, _), t in zip(part, finish(cap, torch.cat([full, z], 1), [x[3] for x in part])):
                        out[r["id"]].setdefault(c["cls"], {})[f"plus_{v}"] = t
                    path.set_evidence(None)
                    if v != "det":                                    # the untrained alternative: the same view, no evidence, no lock on wording
                        for (r, _, c, ids_), t in zip(part, finish(cap, torch.cat([full, z], 1), [x[3] for x in part])):
                            out[r["id"]][c["cls"]][f"re_{v}"] = t
                n += len(part)
                if n % 160 < a.bs:
                    print(split, n, "/", len(jobs), flush=True)
        cache.save_json(out, dst)


if __name__ == "__main__":
    main()
