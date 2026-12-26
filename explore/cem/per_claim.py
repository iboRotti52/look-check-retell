"""The trained CEM pathway as an executor: doubt one claim, endorse the others, let Retell write (docs/RETELL_S4_PROTOKOL.md, "Birleşimde CEM"). GPU.

    python explore/cem/per_claim.py --name ours_cem_lcr4 --split cocofit0 cocofit1 cocofit2
Writes explore/cem/out/<name>_<split>.json = {image: {class: {"cem": text, "cem_prefix": the same with the draft kept up to the doubted
phrase, "cem_none": text without evidence}}} for every claim COCO can judge.
A gate chosen later picks the claims, so this never needs to know it. Finished splits are skipped.
"""
import argparse
import runpy
import sys
from pathlib import Path

import nltk
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "scripts"), str(HERE.parent / "evidence")]
from lcr import cache, chair, claims, coco, config, evidence, pipeline, retell, subtract  # noqa: E402
from lcr.vocab import KIND  # noqa: E402

P, OUT = config.CACHE / "pipeline", HERE / "out"


def doubt_one(recs, j):
    """Evidence that says: claim j is wrong, everything else is right. Check's own substitute is kept when it named one."""
    out = []
    for i, r in enumerate(recs):
        if r.get("tau_claim") is None or KIND[r["claim"]] == "person":
            out.append(r)
        elif i == j:
            out.append(r if r["verdict"] == "contradicted" else evidence.withdraw(r))
        else:
            out.append(evidence.endorse(r) if r["verdict"] == "contradicted" else r)
    return out


def locked(draft, cls):
    """Words of the draft that stay: everything before the doubted phrase and the preposition or verb form that attaches it."""
    ws = claims.words(draft)
    at = next((c.index for c in claims.extract_from_words(ws) if c.cls == cls), None)
    if at is None:
        return []
    tags = [t for _, t in nltk.pos_tag(ws)]
    span = subtract.phrase(ws, tags, at)
    s = span[0] if span else at
    while not span and s and (ws[s - 1] in subtract.DET | {"and"} or tags[s - 1][:2] in ("JJ", "NN")):
        s -= 1                                                        # 'a brown and black [dog]': its adjectives go too
    while s and ws[s - 1] in subtract.PREP | subtract.CARRY | {"and", "of"}:
        s -= 1
    return ws[:s]


@torch.no_grad()
def finish(cap, emb, prefix_ids):
    """Beam search that continues prefixes of one token length."""
    start = torch.tensor(prefix_ids, device=emb.device)
    kw = {**config.GEN_KWARGS, "min_new_tokens": 1}
    return cap.decode(cap.model.text_decoder.generate(
        input_ids=start, attention_mask=torch.ones_like(start), eos_token_id=cap.sep, pad_token_id=cap.pad, encoder_hidden_states=emb,
        encoder_attention_mask=torch.ones(emb.shape[:2], dtype=torch.long, device=emb.device), **kw))


def main():
    from human_gate import coco_object
    from lcr.captioner import Captioner
    from lcr.region_evidence import RegionChecker
    ap = argparse.ArgumentParser(); ap.add_argument("--name", default="ours_cem_lcr4"); ap.add_argument("--split", nargs="+", required=True)
    ap.add_argument("--bs", type=int, default=32); a = ap.parse_args()
    config.require_frozen(*a.split); coco.register(); OUT.mkdir(exist_ok=True)
    train = runpy.run_path(str(config.ROOT / "scripts" / "06_train_retell.py"), run_name="retell_train")
    metric, th = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), pipeline.thresholds()
    cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt"))
    path = retell.RetellPathway(cap.model).to(cap.dev).install(cap.model.text_decoder)
    retell.load_pathway_state(path, torch.load(config.CACHE / "ckpt" / f"retell_{a.name}_A.pt", map_location=cap.dev)).eval()
    for split in a.split:
        dst = OUT / f"{a.name}_{split}.json"
        if dst.exists():
            continue
        rows, sig = cache.load_json(P / f"A_{split}_lcr4.json"), cache.load_json(P / f"A_{split}_lcr4_capsig.json")
        bank = train["Bank"](rows, RegionChecker.load().queries)
        jobs = [(r, j, c) for r in rows for j, c in enumerate(r["claims"]) if subtract.eligible(c, sig[r["id"]]) and coco_object(r["draft"], c, metric)]
        out = {r["id"]: {} for r in rows}
        for kind in ("cem", "cem_none"):
            for s in range(0, len(jobs), a.bs):
                part, feats = jobs[s:s + a.bs], []
                for r, j, c in part:
                    prop, scores = bank.prop_scores(r["id"])
                    feats.append(evidence.features(r, "ours", th, prop, scores, override=doubt_one(evidence.records_for(r, "ours", th), j))[0]
                                 if kind == "cem" else [])
                path.set_evidence(retell.collate(feats).to(cap.dev))
                for (r, j, c), t in zip(part, cap.decode(cap.generate(bank.embeds([r["id"] for r, *_ in part], cap.dev)))):
                    out[r["id"]].setdefault(c["cls"], {})[kind] = t
            print(split, kind, len(jobs), flush=True)
        by_len = {}
        for r, j, c in jobs:
            ids = [cap.bos, *cap.tok(" ".join(locked(r["draft"], c["cls"])).replace("tshirt", "t - shirt"), add_special_tokens=False)["input_ids"]]
            by_len.setdefault(len(ids), []).append((r, j, c, ids))
        for q in by_len.values():
            for s in range(0, len(q), a.bs):
                part, feats = q[s:s + a.bs], []
                for r, j, c, _ in part:
                    prop, scores = bank.prop_scores(r["id"])
                    feats.append(evidence.features(r, "ours", th, prop, scores, override=doubt_one(evidence.records_for(r, "ours", th), j))[0])
                path.set_evidence(retell.collate(feats).to(cap.dev))
                for (r, j, c, _), t in zip(part, finish(cap, bank.embeds([r["id"] for r, *_ in part], cap.dev), [x[3] for x in part])):
                    out[r["id"]][c["cls"]]["cem_prefix"] = t
        print(split, "cem_prefix", len(jobs), flush=True)
        path.set_evidence(None)
        cache.save_json(out, dst)


if __name__ == "__main__":
    main()
