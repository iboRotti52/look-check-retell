"""T4, only after 'signal yes': LCR-S with the Look gate and its Look-free twin on COCO dev, for scripts/55 score."""
import numpy as np
import torch

from look_common import DEV, OUT, P, cache, config, data, flagged, load, register, subtract
from lcr.captioner import Captioner

if __name__ == "__main__":
    register()
    if not (OUT / "look_models.json").exists():
        raise SystemExit("no look_models.json: the pre-registered answer was not 'yes', so no output is made")
    models, cap = cache.load_json(OUT / "look_models.json"), Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt"))
    for split in DEV:
        rows, sig, share, probe = load(split); mm = cache.open_blip(split)

        def scorer(iid):
            emb = torch.from_numpy(np.array(mm[data.parse_id(iid)[1]])).float().to(cap.dev)
            return lambda texts: subtract.fluency(cap, emb, texts)
        for gate in models["gates"]:
            bad = {r["id"]: flagged(r, sig[r["id"]], share[r["id"]], models, gate, probe[r["id"]]) for r in rows}
            made = {r["id"]: subtract.edit(r, bad[r["id"]], scorer(r["id"])) for r in rows}
            changed = {r["id"] for r in rows if made[r["id"]] != r["draft"]}
            twin = subtract.random_twin(rows, sig, bad, changed, np.random.default_rng(config.SEED), scorer)
            for name, c in ((gate, made), (gate + "@rand", {r["id"]: twin.get(r["id"], r["draft"]) for r in rows})):
                cache.save_json(dict(system=name, captions=c, bundle_id=rows[0]["bundle_id"]), P / f"coco_eval_{split}_{name}.json")
            print(split, gate, "changed", len(changed), "twin", len(twin), flush=True)
