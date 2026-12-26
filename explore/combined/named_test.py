"""Rows @named and @named_ctrl of the final table (protocol, "Adlandıran Retell"): only the claims the frozen gate doubts. GPU, after zoomed.py.

    python explore/combined/named_test.py centre                  # once, before the freeze -> naming_centre.json (cocofit, no labels)
    python explore/combined/named_test.py write --split coco0 coco1 ...      # -> explore/combined/out/named_<split>.json
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import final as F  # noqa: E402
import named as N  # noqa: E402
from compare import worst  # noqa: E402
from lcr import cache, chair, claims, coco, config, data, naming, trust  # noqa: E402

CENTRE = HERE / "naming_centre.json"


def centre():
    _, c = N.names_of(); cache.save_json(dict(names=naming.NAMES, centre=c.tolist(), source="cocofit, 400 other-place crops, no labels"), CENTRE)


def write(splits, bs=8):
    import torch
    import zoomed as Z
    from second_look import best_logits, control_box, crop_box
    from lcr import check
    from lcr.captioner import Captioner
    config.require_frozen(*splits); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); gate = cache.load_json(HERE / "gate_clean.json"); saved = cache.load_json(CENTRE); assert saved["names"] == naming.NAMES
    det = check.Detector(); q = det.text_embeddings([naming.WORD.get(n, n) for n in naming.NAMES]); cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt")); mid = np.array(saved["centre"])
    for split in splits:
        dst = HERE / "out" / f"named_{split}.json"
        if dst.exists():
            continue
        rows, T, _ = F.load([split], metric); p = np.array([trust.p_supported(gate, [t[f] for f in gate["features"]]) for t in T]); R = {r["id"]: r for r in rows}; out, rng = {}, np.random.default_rng(config.SEED)
        for i, j in worst(T, p).items():
            r, cls, obj = R[i], T[j]["cls"], T[j]["obj"]; c = next(x for x in r["claims"] if x["cls"] == cls); im = data.load_image(i); a = crop_box(c["rec_att"]["regions"][0]["box"], *im.size); b, _ = control_box(a, *im.size, rng)
            ws = claims.words(r["draft"]); at = next(x.index for x in claims.extract_from_words(ws) if x.cls == cls); e = out.setdefault(i, {}).setdefault(cls, {})
            look = Z.crop(im, Z.square(Z.boxes(r, c, im.size, Z.MARGIN)[0]["look"], im.size, Z.MARGIN)); emb = torch.cat([Z.encode(cap, [im]), Z.encode(cap, [look])], 1)
            for tag, prop in zip(("named", "named_ctrl"), det.proposals([im.crop(tuple(int(round(v)) for v in k)) for k in (a, b)])):
                n = naming.name(best_logits(prop, q), obj, mid); e[f"{tag}_as"] = n
                if n:
                    pre = " ".join(naming.prefix(ws, at, n)).replace("tshirt", "t - shirt"); e[tag] = Z.finish(cap, emb, [[cap.bos, *cap.tok(pre, add_special_tokens=False)["input_ids"]]])[0]
        cache.save_json(out, dst); print(split, len(out), "doubted claims", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["centre", "write"]); ap.add_argument("--split", nargs="+", default=[]); a = ap.parse_args(); coco.register()
    centre() if a.cmd == "centre" else write(a.split)
