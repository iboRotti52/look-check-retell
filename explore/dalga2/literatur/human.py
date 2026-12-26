"""Do our witnesses see what PEOPLE marked as wrong? (agent "literatur"; BEKLENTI.md). M-HalDetect pieces on the pictures shared with cocofit / cocodev.

    LCR_DEVICE=cpu .venv/bin/python explore/dalga2/literatur/human.py eye <M-HalDetect folder>      # stored eye, seconds -> human.json, tmp/pieces.json
    .venv/bin/python explore/dalga2/literatur/human.py itm [seconds]                                 # BLIP-ITM on every piece, under the model lock -> tmp/itm.json, human.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT)]
from lcr import cache, chair, coco, config  # noqa: E402


def auroc(score, bad):
    s, b = np.asarray(score, float), np.asarray(bad, bool); r = np.argsort(np.argsort(s, kind="stable"), kind="stable").astype(float)
    for v in np.unique(s): r[s == v] = r[s == v].mean()
    return float((r[b].sum() - b.sum() * (b.sum() - 1) / 2) / (b.sum() * (~b).sum()))


def read(rows, key, boots=1000):
    """AUROC of a high `key` for a marked fault, interval by picture."""
    if len({r["bad"] for r in rows}) < 2: return None
    by = {}; [by.setdefault(r["image"], []).append(r) for r in rows]; I = list(by); rng = np.random.default_rng(415); a = auroc([r[key] for r in rows], [r["bad"] for r in rows]); B = []
    for _ in range(boots):
        q = [r for i in rng.integers(0, len(I), len(I)) for r in by[I[i]]]
        if 0 < sum(r["bad"] for r in q) < len(q): B.append(auroc([r[key] for r in q], [r["bad"] for r in q]))
    return dict(n=len(rows), faults=sum(r["bad"] for r in rows), pictures=len(I), auroc=round(a, 3), ci95=np.quantile(B, [.025, .975]).round(3).tolist())


def pieces(folder):
    coco.register(); name = {}
    for part in ("fit", "dev"):
        for n, r in enumerate(coco.manifest(part)): name[r["file"]] = f"{coco.split_name(n // coco.SHARD, part)}_{n % coco.SHARD:04d}"
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); logit = {}
    for s in ("cocofit0", "cocofit1", "cocofit2", "cocodev0", "cocodev1"):
        z = np.load(config.CACHE / f"learned/tag_{s}.npz"); names = list(map(str, z["names"])); logit |= {str(i): dict(zip(names, map(float, v))) for i, v in zip(z["ids"], z["logits"])}
    P = []
    for r in (r for s in ("train", "val") for r in json.loads((Path(folder) / f"{s}_raw.json").read_text()) if r["image"] in name):
        i = name[r["image"]]; truth = metric.ground_truth(coco.row(i)["objects"], coco.row(i)["captions"])
        for a in r["annotations"]:
            if a["label"] not in ("ACCURATE", "INACCURATE") or len(a["text"].split()) < 2: continue
            o = sorted(set(metric.mentions(a["text"]))); P.append(dict(image=i, text=a["text"], bad=a["label"] == "INACCURATE", objects=o, doubt=-min(logit[i][x] for x in o) if o else None, absent=[x for x in o if x not in truth]))
    (HERE / "tmp/pieces.json").write_text(json.dumps(P)); return P


def eye(folder):
    P = pieces(folder); out = {}
    for part in ("cocofit", "cocodev"):
        Q = [p for p in P if p["image"].startswith(part)]; N = [p for p in Q if p["objects"]]; bad = [p for p in Q if p["bad"]]; clean = lambda R: sum(p["bad"] for p in R) / max(1, len(R))
        for p in N: p["chair"] = float(bool(p["absent"]))
        out[part] = dict(pieces=len(Q), faults=len(bad), eye=read(N, "doubt"), definition=read(N, "chair"), faults_naming_no_object=sum(not p["objects"] for p in bad), marked_wrong=dict(names_an_absent_object=[round(clean([p for p in N if p["absent"]]), 3), sum(bool(p["absent"]) for p in N)], all_objects_there=[round(clean([p for p in N if not p["absent"]]), 3), sum(not p["absent"] for p in N)], no_object=[round(clean([p for p in Q if not p["objects"]]), 3), sum(not p["objects"] for p in Q)]))
    save(out); print(json.dumps(out, indent=1))


def save(d):
    F = HERE / "human.json"; o = json.loads(F.read_text()) if F.exists() else {}
    for k, v in d.items(): o.setdefault(k, {}).update(v)
    F.write_text(json.dumps(o, indent=1))


def itm(limit=240):
    import torch
    from transformers import BlipForImageTextRetrieval, BlipProcessor
    from lcr import data
    t0 = time.time(); coco.register(); P = json.loads((HERE / "tmp/pieces.json").read_text()); F = HERE / "tmp/itm.json"; S = json.loads(F.read_text()) if F.exists() else {}; by = {}
    for p in P:
        if p["text"] not in S.get(p["image"], {}) and (coco.IMAGES / coco.row(p["image"])["file"]).exists(): by.setdefault(p["image"], []).append(p["text"])
    todo = sorted(by, key=lambda i: (not i.startswith("cocodev"), i)); name = "Salesforce/blip-itm-base-coco"; T = BlipProcessor.from_pretrained(name, local_files_only=True); M = BlipForImageTextRetrieval.from_pretrained(name, local_files_only=True).to(config.device()).eval()
    with torch.no_grad():
        for i in todo:
            if time.time() - t0 > limit: break
            v = M.vision_model(pixel_values=T(images=data.load_image(i), return_tensors="pt")["pixel_values"].to(M.device))[0]; x = list(dict.fromkeys(by[i])); e = T.tokenizer(x, return_tensors="pt", padding=True, truncation=True, max_length=60).to(M.device); w = v.expand(len(x), -1, -1)
            h = M.text_encoder(input_ids=e["input_ids"], attention_mask=e["attention_mask"], encoder_hidden_states=w, encoder_attention_mask=torch.ones(w.shape[:2], dtype=torch.long, device=M.device)).last_hidden_state; z = M.itm_head(h[:, 0]).float(); S.setdefault(i, {}).update(zip(x, (z[:, 1] - z[:, 0]).tolist()))
    F.write_text(json.dumps(S)); print(len(S), "pictures,", round(time.time() - t0), "s"); out = {}
    for part in ("cocofit", "cocodev"):
        Q = [p | dict(itm=-S[p["image"]][p["text"]]) for p in P if p["image"].startswith(part) and p["text"] in S.get(p["image"], {})]; out[part] = dict(itm_all=read(Q, "itm"), itm_objects=read([p for p in Q if p["objects"]], "itm"), itm_no_object=read([p for p in Q if not p["objects"]], "itm"))
    save(out); print(json.dumps(out, indent=1))


if __name__ == "__main__": eye(sys.argv[2]) if sys.argv[1] == "eye" else itm(*map(float, sys.argv[2:3]))
