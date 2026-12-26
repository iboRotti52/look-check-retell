"""A second witness that has not seen COCO: SigLIP (docs/RETELL_S4_PROTOKOL.md, "Temiz ikinci tanık").

    python explore/witness/siglip.py extract --stems A_cocofit0_lcr4 ...     # GPU -> data/cache/pipeline/<stem>_siglip.json
    python explore/witness/siglip.py decide                                  # CPU -> gate_siglip.json if the rule adopts it
Per image: logits of all vocabulary classes on the whole image; per eligible claim: the claimed class on Look's crop.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; E = HERE.parent
sys.path[:0] = [str(E / "combined"), str(E / "zoom"), str(E / "second_look"), str(E / "evidence"), str(HERE.parents[1]), str(HERE.parents[1] / "scripts")]
from lcr import cache, coco, config, data, subtract  # noqa: E402
from lcr.vocab import CLASSES  # noqa: E402

P, MODEL, MARGIN = config.CACHE / "pipeline", "google/siglip-so400m-patch14-384", 1.2


def extract(stems, bs=32):
    import torch
    from transformers import AutoModel, AutoProcessor
    from zoom import crop, square
    dev = config.device(); model, proc = AutoModel.from_pretrained(MODEL, torch_dtype=torch.float16 if dev.type == "cuda" else torch.float32).to(dev).eval(), AutoProcessor.from_pretrained(MODEL)
    unit = lambda x: torch.nn.functional.normalize((x if torch.is_tensor(x) else x.pooler_output).float(), dim=-1)
    with torch.no_grad():
        tok = proc(text=[f"a photo of a {c}" for c in CLASSES], padding="max_length", return_tensors="pt").to(dev); text = unit(model.get_text_features(**tok))

        def score(ims):
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev, model.dtype)
            return (unit(model.get_image_features(pixel_values=px)) @ text.T * model.logit_scale.exp().float() + model.logit_bias.float()).cpu().numpy()
        for stem in stems:
            dst = P / f"{stem}_siglip.json"
            if dst.exists():
                continue
            side = "A_validation_look4" if stem == "A_validation_lcr4" else stem
            rows, sig = cache.load_json(P / f"{stem}.json"), cache.load_json(P / f"{side}_capsig.json")
            jobs = [(r["id"], None, None) for r in rows] + [(r["id"], c["cls"], c["rec_att"]["regions"][0]["box"]) for r in rows for c in r["claims"]
                                                            if subtract.eligible(c, sig[r["id"]]) and c["rec_att"].get("regions") and c["rec_att"]["regions"][0]["box"]]
            out = {r["id"]: dict(whole=None, crop={}) for r in rows}

            def view(j):
                im = data.load_image(j[0])
                return im if j[1] is None else crop(im, square(j[2], im.size, MARGIN))
            with ThreadPoolExecutor(8) as ex:
                for s in range(0, len(jobs), bs):
                    part = jobs[s:s + bs]
                    for (i, c, _), v in zip(part, score(list(ex.map(view, part)))):
                        if c is None:
                            out[i]["whole"] = v.round(3).tolist()
                        else:
                            out[i]["crop"][c] = round(float(v[CLASSES.index(c)]), 3)
            cache.save_json(out, dst); print(stem, len(rows), "images", len(jobs) - len(rows), "crops", flush=True)


def class_means():
    """Unsupervised centre of every class: its mean whole-image logit over the cocofit images."""
    return np.mean([v["whole"] for k in range(3) for v in cache.load_json(P / f"A_cocofit{k}_lcr4_siglip.json").values()], 0)


def signal(record, cls, means):
    j = CLASSES.index(cls)
    return max(record["whole"][j], record["crop"].get(cls, -np.inf)) - float(means[j])


def decide():
    import analyse as second
    import final_gate as G
    G.SOURCES = ("",); T = G.load(); mu = class_means(); S = {i: v for k in range(3) for i, v in cache.load_json(P / f"A_cocofit{k}_lcr4_siglip.json").items()}
    for t in T:
        t["siglip"] = signal(S[t["id"]], t["cls"], mu)
    y, src = np.array([t["right"] for t in T]), np.zeros(len(T), int); ids, img = np.unique([t["id"] for t in T], return_inverse=True)
    fold = np.random.default_rng(415).integers(0, 5, len(ids))[img]; W = np.random.default_rng(415).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 1000); R = {}
    for n, f in (("belief", G.BASE), ("belief+siglip", [*G.BASE, "siglip"]), ("siglip alone", ["siglip"])):
        X = np.c_[tuple(np.array([t[k] for t in T]) for k in f)].astype(float); p = np.zeros(len(y))
        for g in range(5):
            p[fold == g] = G.predict(G.fit(X[fold != g], y[fold != g], src[fold != g], [0]), X[fold == g])
        flag = p < .5; per = np.bincount(img, np.where(flag, np.where(y, -1., 1.), 0.), len(ids)); b = 100 * (W @ per) / 3000
        R[n] = dict(U=float(100 * per.sum() / 3000), se=float(b.std()), ci95=np.quantile(b, [.025, .975]).tolist(), wrong=int((flag & ~y).sum()), right=int((flag & y).sum()), auroc=second.auc(p, y, np.ones(len(y))))
        print(n, {k: np.round(v, 3).tolist() for k, v in R[n].items()})
    a, b = R["belief+siglip"], R["belief"]; ok = a["U"] - a["se"] > b["U"]; print("adopted:", ok)
    X = np.c_[tuple(np.array([t[k] for t in T]) for k in (*G.BASE, "siglip"))].astype(float)
    cache.save_json(dict(G.fit(X, y, src, [0]), features=[*G.BASE, "siglip"], name="belief+siglip", data="beam", adopted=bool(ok), class_means=mu.tolist(), report=R), E / "combined" / "gate_siglip.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["extract", "decide"]); ap.add_argument("--stems", nargs="+", default=[]); a = ap.parse_args()
    config.require_frozen(*a.stems); coco.register()
    extract(a.stems) if a.cmd == "extract" else decide()
