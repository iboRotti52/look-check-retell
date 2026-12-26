"""Two controls for BLIP-ITM on pieces that people marked (BEKLENTI.md, second part) -> human.json "controls".

    .venv/bin/python explore/dalga2/literatur/controls.py other     # same pieces, the next picture of the same split; under the model lock, about 2.5 minutes -> tmp/itm_other.json
    LCR_DEVICE=cpu .venv/bin/python explore/dalga2/literatur/controls.py read
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[2])]
import bound  # noqa: E402
import human  # noqa: E402
from lcr import coco, config, data  # noqa: E402

LOAD = lambda f: json.loads((HERE / "tmp" / f).read_text())


def other():
    import torch
    from transformers import BlipForImageTextRetrieval, BlipProcessor
    t0 = time.time(); coco.register(); S = LOAD("itm.json"); F = HERE / "tmp/itm_other.json"; O = json.loads(F.read_text()) if F.exists() else {}; nxt = {}
    for part in ("cocodev", "cocofit"):
        I = sorted(i for i in S if i.startswith(part)); nxt |= dict(zip(I, I[1:] + I[:1]))
    name = "Salesforce/blip-itm-base-coco"; T = BlipProcessor.from_pretrained(name, local_files_only=True); M = BlipForImageTextRetrieval.from_pretrained(name, local_files_only=True).to(config.device()).eval()
    with torch.no_grad():
        for i, j in nxt.items():
            if i in O: continue
            if time.time() - t0 > 230: break
            v = M.vision_model(pixel_values=T(images=data.load_image(j), return_tensors="pt")["pixel_values"].to(M.device))[0]; x = list(S[i]); e = T.tokenizer(x, return_tensors="pt", padding=True, truncation=True, max_length=60).to(M.device); w = v.expand(len(x), -1, -1)
            h = M.text_encoder(input_ids=e["input_ids"], attention_mask=e["attention_mask"], encoder_hidden_states=w, encoder_attention_mask=torch.ones(w.shape[:2], dtype=torch.long, device=M.device)).last_hidden_state; z = M.itm_head(h[:, 0]).float(); O[i] = dict(zip(x, (z[:, 1] - z[:, 0]).tolist()))
    F.write_text(json.dumps(O)); print(len(O), "of", len(nxt), "pictures", round(time.time() - t0), "s")


def difference(rows, a, b, boots=1000):
    by = {}; [by.setdefault(r["image"], []).append(r) for r in rows]; I = list(by); rng = np.random.default_rng(415); D = []
    for _ in range(boots):
        q = [r for i in rng.integers(0, len(I), len(I)) for r in by[I[i]]]; y = [r["bad"] for r in q]; D.append(human.auroc([r[a] for r in q], y) - human.auroc([r[b] for r in q], y))
    return np.quantile(D, [.025, .975]).round(3).tolist()


def read():
    P, S = LOAD("pieces.json"), LOAD("itm.json"); O = LOAD("itm_other.json") if (HERE / "tmp/itm_other.json").exists() else {}; out = {}; rank = lambda v: np.argsort(np.argsort(v)) / len(v)
    for part in ("cocofit", "cocodev"):
        Q = [p | dict(itm=-S[p["image"]][p["text"]]) for p in P if p["image"].startswith(part) and p["text"] in S.get(p["image"], {})]
        for i in {q["image"] for q in Q}:
            R = [q for q in Q if q["image"] == i]; m = np.mean([q["itm"] for q in R])
            for q in R: q["inside"] = q["itm"] - m
        for q in Q: q["words"] = len(q["text"].split())
        N = [q for q in Q if q["objects"]]
        for q, a, b in zip(N, rank([q["itm"] for q in N]), rank([q["doubt"] for q in N])): q["both"] = a + b
        top = sorted(Q, key=lambda q: -q["itm"])[:len(Q) // 10]; r = dict(all=human.read(Q, "itm"), less_the_picture_mean=human.read(Q, "inside"), length_only=human.read(Q, "words"), no_absent_object=human.read([q for q in Q if not q["absent"]], "itm"), objects_itm=human.read(N, "itm"), objects_eye=human.read(N, "doubt"), objects_both=human.read(N, "both"), base_rate=round(float(np.mean([q["bad"] for q in Q])), 3), precision_top_tenth=round(float(np.mean([q["bad"] for q in top])), 3))
        r |= {f"kind {k}": human.read([q for q in Q if not q["absent"] and re.search(e, q["text"].lower())], "itm") for k, e in bound.KINDS.items()}
        if O:
            Z = [q | dict(other=-O[q["image"]][q["text"]]) for q in Q if q["image"] in O]; r |= dict(other_picture=human.read(Z, "other"), true_minus_other=[round(human.auroc([q["itm"] for q in Z], [q["bad"] for q in Z]) - human.auroc([q["other"] for q in Z], [q["bad"] for q in Z]), 3), difference(Z, "itm", "other")])
        out[part] = r; print(part, *(f"\n  {k}: {v}" for k, v in r.items()))
    human.save(dict(controls=out))


if __name__ == "__main__": other() if sys.argv[1] == "other" else read()
