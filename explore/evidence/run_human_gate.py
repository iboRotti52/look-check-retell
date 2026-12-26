"""The one dev comparison of Rota 2: LCR-S driven by the human-label gate, and its random twin. GPU, same operator as scripts/57.

    python explore/evidence/run_human_gate.py            # cocodev0 cocodev1 -> coco_eval_<split>_S-human{,@rand}.json
Needs the dev records, _capsig, _cons (colab/run_dev_compare.sh makes them) and, only if the gate uses it, _vqaword (t4_vqa_witness.py).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import human_gate as hg  # noqa: E402
from lcr import cache, coco, config, data, subtract  # noqa: E402

P, GATE = config.CACHE / "pipeline", "S-human"


def main(splits=("cocodev0", "cocodev1")):
    human = json.loads((HERE / "human_gate.json").read_text())
    if not human["dev_run"]:
        raise SystemExit("the stopping rule in PLAN.md says no dev run")
    paths = {(s, n): P / f"coco_eval_{s}_{n}.json" for s in splits for n in (GATE, GATE + "@rand")}
    if any(p.exists() for p in paths.values()):
        raise SystemExit("dev was already read once with this gate")
    from lcr.captioner import Captioner
    coco.register(); cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt"))
    for split in splits:
        stem = f"A_{split}_lcr4"; rows, sig = cache.load_json(P / f"{stem}.json"), cache.load_json(P / f"{stem}_capsig.json")
        share = {i: v["sample"] for i, v in cache.load_json(P / f"{stem}_cons.json").items()}
        if {r["bundle_id"] for r in rows} != {human["bundle_id"]}:
            raise SystemExit(f"{split}: records come from another Check bundle")
        if "vqa_word" in human["gates"][GATE]["features"]:
            w = cache.load_json(P / f"{stem}_vqaword.json"); sig = {i: hg.with_witness(s, w.get(i, {})) for i, s in sig.items()}
        mm, memo = cache.open_blip(split), {}

        def scorer(iid):
            def score(texts):
                if any((iid, t) not in memo for t in texts):
                    emb = torch.from_numpy(np.array(mm[data.parse_id(iid)[1]])).float().to(cap.dev)
                    memo.update({(iid, t): v for t, v in zip(texts, subtract.fluency(cap, emb, texts))})
                return np.array([memo[iid, t] for t in texts])
            return score

        bad = {r["id"]: hg.flagged(r, sig[r["id"]], share[r["id"]], dict(human=human), GATE) for r in rows}
        caps = {r["id"]: subtract.edit(r, bad[r["id"]], scorer(r["id"])) for r in rows}
        changed = {r["id"] for r in rows if caps[r["id"]] != r["draft"]}
        twin = subtract.random_twin(rows, sig, bad, changed, np.random.default_rng(config.SEED), scorer)
        for name, c in ((GATE, caps), (GATE + "@rand", {r["id"]: twin.get(r["id"], r["draft"]) for r in rows})):
            cache.save_json(dict(system=name, captions=c, bundle_id=human["bundle_id"]), paths[split, name])
            print(split, name, "changed", sum(c[r["id"]] != r["draft"] for r in rows), "of", len(rows), flush=True)


if __name__ == "__main__":
    main()
