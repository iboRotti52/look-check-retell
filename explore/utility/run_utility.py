"""The one COCO dev run of Yön U: every arm of utility_model.json and its random twin, worded by the frozen captioner. GPU.

    python explore/utility/run_utility.py            # cocodev0 cocodev1 -> data/cache/pipeline/coco_eval_<split>_<arm>{,@rand}.json
Needs the dev records, _capsig, _cons and _allscores.npz (extract.py), blip/<split>.f16.npy and decoder_A.pt. Finished shards are skipped;
dev_read.json remembers which fitted model has read dev, and another one is refused.
"""
import hashlib
import json

import numpy as np
import torch

import utility as u
from fit_utility import read
from lcr import cache, chair, coco, config, data, subtract

HERE, P = u.HERE, config.CACHE / "pipeline"


def main(splits=("cocodev0", "cocodev1")):
    text = (HERE / "utility_model.json").read_text(); model, seen = json.loads(text), HERE / "dev_read.json"
    if not model["dev_run"]:
        raise SystemExit("the stopping rule in PLAN.md says no dev run")
    tag = hashlib.sha256(text.encode()).hexdigest()[:16]
    if seen.exists() and json.loads(seen.read_text())["model"] != tag:
        raise SystemExit("dev was already read with another fitted model")
    arms = {a: m for a, m in model["arms"].items() if m["where"] or a in ("U-cut", "U-det", "U-cap")}       # without substitution the others equal U-cut
    out = lambda s, n: P / f"coco_eval_{s}_{n}.json"
    todo = [s for s in splits if not all(out(s, a + t).exists() for a in arms for t in ("", "@rand"))]
    if not todo:
        return
    from lcr.captioner import Captioner
    coco.register(); cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt"))
    judge = u.Judge(chair.Chair.load(coco.ROOT / "chair_synonyms.txt"))
    for split in todo:
        stem = f"A_{split}_lcr4"; rows, sigs, shares, X, R = read([(stem, stem)])
        if {r["bundle_id"] for r in rows} != {model["bundle_id"]}:
            raise SystemExit(f"{split}: records come from another Check bundle")
        seen.write_text(json.dumps(dict(model=tag)))
        ss, mm, memo = u.slots(rows, sigs, shares, X, R, judge), cache.open_blip(split), {}

        def scorer(iid):
            def score(texts):
                new = [t for t in dict.fromkeys(texts) if (iid, t) not in memo]
                if new:
                    emb = torch.from_numpy(np.array(mm[data.parse_id(iid)[1]])).float().to(cap.dev)
                    memo.update({(iid, t): v for t, v in zip(new, subtract.fluency(cap, emb, new))})
                return np.array([memo[iid, t] for t in texts])
            return score

        for arm, m in arms.items():
            if all(out(split, arm + t).exists() for t in ("", "@rand")):
                continue
            known = {id(s): u.probabilities(m, s) for s in ss}; prob = lambda s: known[id(s)]
            caps, logs = u.run(rows, ss, prob, scorer); twin = u.random_twin(rows, ss, prob, logs, scorer)
            for name, c in ((arm, caps), (arm + "@rand", twin)):
                tmp = out(split, name).with_suffix(".tmp"); cache.save_json(dict(system=name, captions=c, bundle_id=model["bundle_id"]), tmp); tmp.rename(out(split, name))
            ops = [g for l in logs.values() for g in l]
            cache.save_json({i: g for i, g in logs.items() if g}, HERE / f"dev_edits_{split}_{arm}.json")
            print(split, arm, "changed", sum(caps[r["id"]] != r["draft"] for r in rows), "twin", sum(twin[r["id"]] != r["draft"] for r in rows),
                  "cuts", sum(g[0] == "cut" for g in ops), "swaps", sum(g[0] == "swap" for g in ops), flush=True)


if __name__ == "__main__":
    main()
