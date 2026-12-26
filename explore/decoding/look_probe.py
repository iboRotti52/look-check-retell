"""T4: blank Look's box, the detector's box and same-size controls in the pixels; read the word's log-probability each time.

    python explore/decoding/look_probe.py --split cocofit0 cocofit1 cocofit2 cocodev0 cocodev1 [--limit 20]
Writes explore/decoding/out/look_probe_<split>.json = {image id: {class: {...}}}. Finished splits are skipped.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from look_common import FILLS, OUT, P, cache, config, data, register, subtract
from lcr import claims
from lcr.region_evidence import RegionChecker, proposal_logits, rival_matrix
from lcr.vocab import CLASS_INDEX

BOXES = ("look", "look_c1", "look_c2", "det", "det_c1", "det_c2")


def overlap(box, boxes):
    """Share of `box` covered by each of `boxes` (all the same size as `box` here)."""
    w = np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0])
    h = np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1])
    return np.clip(w, 0, None) * np.clip(h, 0, None) / max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)


def controls(box, rng, n=256):
    """Two boxes of the same size inside the image, drawn from the positions that overlap `box` least."""
    box = np.clip(np.asarray(box, float), 0, 1)
    w, h = box[2] - box[0], box[3] - box[1]
    xy = np.r_[rng.random((n, 2)), [[0, 0], [0, 1], [1, 0], [1, 1]]] * [1 - w, 1 - h]
    b = np.c_[xy, xy + [w, h]]; o = overlap(box, b)
    pool = np.flatnonzero(o <= max(.1, np.sort(o)[1]))
    j = rng.choice(pool, 2, replace=False)
    return b[j], o[j]


def pixels(box, size=384):
    x0, y0, x1, y1 = np.clip(box, 0, 1) * size
    x0, y0 = min(int(x0), size - 1), min(int(y0), size - 1)
    return x0, y0, max(int(np.ceil(x1)), x0 + 1), max(int(np.ceil(y1)), y0 + 1)


def fill(img, box, how):
    """img (3, H, W). mean: mean colour outside the box; blur: 32-pixel averages, smoothly interpolated."""
    x0, y0, x1, y1 = pixels(box, img.shape[-1]); out = img.clone()
    if how == "mean":
        keep = torch.ones(img.shape[1:], dtype=torch.bool, device=img.device); keep[y0:y1, x0:x1] = False
        src = img[:, keep].mean(1) if keep.any() else img.mean((1, 2))
        out[:, y0:y1, x0:x1] = src[:, None, None]
    else:
        s = img.shape[-1]
        low = torch.nn.functional.interpolate(torch.nn.functional.avg_pool2d(img[None], s // 12), size=(s, s), mode="bilinear")[0]
        out[:, y0:y1, x0:x1] = low[:, y0:y1, x0:x1]
    return out


def region_scores(row, prop, checker, rng):
    """Rival-aware class scores: image-wide, at Look's boxes, at another word's boxes, at random proposals."""
    lg = proposal_logits(prop, checker.queries); v = rival_matrix(lg, checker.M, checker.bundle["rival_weight"])
    out = {}
    for c in row["claims"]:
        k, top = CLASS_INDEX[c["cls"]], c["rec_att"].get("region_indices") or []
        other = [x["rec_att"]["region_indices"] for x in row["claims"] if x["cls"] != c["cls"] and x["rec_att"].get("region_indices")]
        pick = lambda t: float(v[np.asarray(t), k].max()) if len(t) else None
        out[c["cls"]] = dict(X=float(v[:, k].max()) if len(v) else None, R_look=pick(top),
                             R_other=pick(other[int(rng.integers(len(other)))]) if other else None,
                             R_rand=pick(rng.choice(len(v), min(max(len(top), 1), len(v)), replace=False)) if len(v) else None)
    return out


@torch.no_grad()
def word_logprob(cap, views, ids, pos, bs):
    """log p(first piece of the word | view, draft prefix) for each (view, prefix, position)."""
    out = []
    for s in range(0, len(views), bs):
        px = torch.stack(views[s:s + bs]); n = max(pos[s:s + bs])
        inp = torch.full((len(px), n), cap.pad, dtype=torch.long, device=cap.dev); mask = torch.zeros_like(inp)
        for j, (t, p) in enumerate(zip(ids[s:s + bs], pos[s:s + bs])):
            inp[j, :p] = t[:p]; mask[j, :p] = 1
        with torch.autocast(cap.dev.type, torch.float16, enabled=cap.dev.type == "cuda"):
            emb = cap.model.vision_model(pixel_values=px)[0]
            logits = cap.decoder_forward(inp, mask, emb).logits
        r = torch.arange(len(px), device=cap.dev); p = torch.tensor(pos[s:s + bs], device=cap.dev)
        lp = torch.log_softmax(logits[r, p - 1].float(), -1)
        out += lp[r, torch.stack([t[q] for t, q in zip(ids[s:s + bs], pos[s:s + bs])])].tolist()
    return out


def probe_image(cap, row, sig, image, prop, checker, bs):
    todo = [c for c in row["claims"] if subtract.eligible(c, sig) and c["rec_att"].get("regions")]
    if not todo:
        return {}
    rng = np.random.default_rng([config.SEED, *row["id"].encode()])
    ids, _ = cap.encode_captions([row["draft"]]); ids = ids[0].to(cap.dev)
    ws, at = cap.word_alignment(ids.cpu()); where = {c.cls: at[c.index] for c in claims.extract_from_words(ws)}
    img = cap.processor(images=[image], return_tensors="pt")["pixel_values"][0].to(cap.dev)
    score = region_scores(row, prop, checker, rng)
    views, pos, key, out = [img], [min(where.values())], [None], {}
    for c in todo:
        p = where[c["cls"]]
        if p != c["pos"]:
            raise ValueError(f"claim alignment changed: {row['id']} {c['cls']}")
        look = np.asarray(c["rec_att"]["regions"][0]["box"], float)
        det = np.asarray(c["rec_det"]["box"] or look, float)
        (l1, l2), ol = controls(look, rng); (d1, d2), od = controls(det, rng)
        boxes = dict(zip(BOXES, (look, l1, l2, det, d1, d2)))
        area = lambda b: float((b[2] - b[0]) * (b[3] - b[1]))
        inter = float(overlap(look, det[None])[0]) * area(look)
        out[c["cls"]] = dict(score[c["cls"]], look_box=look.tolist(), det_box=det.tolist(), look_area=area(look), det_area=area(det),
                             iou_look_det=inter / max(area(look) + area(det) - inter, 1e-9), control_overlap=[*ol.tolist(), *od.tolist()],
                             mean={}, blur={})
        views.append(img); pos.append(p); key.append((c["cls"], "lp", None))
        for f in FILLS:
            for b in BOXES:
                views.append(fill(img, boxes[b], f)); pos.append(p); key.append((c["cls"], f, b))
    for k, v in zip(key[1:], word_logprob(cap, views[1:], [ids] * (len(views) - 1), pos[1:], bs)):
        if k[2] is None:
            out[k[0]]["lp"] = v
        else:
            out[k[0]][k[1]][k[2]] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="+", required=True); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args(); register(); OUT.mkdir(exist_ok=True)
    if any(not s.startswith(("cocofit", "cocodev")) for s in a.split):
        ap.error("only cocofit and cocodev; test is never read here")
    from lcr.captioner import Captioner
    cap, checker = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt")), RegionChecker.load()
    for split in a.split:
        path = OUT / f"look_probe_{split}{'_smoke' if a.limit else ''}.json"
        if path.exists() and not a.limit:
            continue
        rows, sig = cache.load_json(P / f"A_{split}_lcr4.json"), cache.load_json(P / f"A_{split}_lcr4_capsig.json")
        owl, out, t0, gap = cache.OwlCache(split), {}, time.time(), []
        rows = rows[:a.limit or None]
        with ThreadPoolExecutor(4) as ex:
            for s in range(0, len(rows), 64):
                chunk = rows[s:s + 64]
                for r, im in zip(chunk, ex.map(lambda r: data.load_image(r["id"]), chunk)):
                    out[r["id"]] = probe_image(cap, r, sig[r["id"]], im, owl[data.parse_id(r["id"])[1]], checker, a.bs)
                    gap += [abs(v["lp"] - sig[r["id"]][c]["lp"]) for c, v in out[r["id"]].items()]
                print(split, s + len(chunk), "/", len(rows), f"{(time.time() - t0) / 60:.1f} min", flush=True)
        # the same number computed by scripts/21 from the cached features: the probe reads the right word at the right step
        if gap and np.median(gap) > .05:
            raise ValueError(f"unblanked log-probabilities differ from scripts/21: median {np.median(gap):.3f}")
        cache.save_json(out, path)
        print(split, "claims", sum(map(len, out.values())), "median |lp - script 21|", float(np.median(gap)) if gap else None, "->", path)


if __name__ == "__main__":
    main()
