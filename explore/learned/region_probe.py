"""A supervised eye for regions: which COCO object is this detector box? (docs/LOOK_CHECK_DUSUNCE.md). Frozen OWLv2 region embeddings, linear, COCO train2014 human boxes only.

    python explore/learned/region_probe.py extract --part 0 4 --images 16000      # GPU, detector only -> data/cache/learned/probe_<k>of<n>.npz
    python explore/learned/region_probe.py train                                  # -> data/cache/learned/probe.pt, explore/learned/region_probe.json
    python explore/learned/region_probe.py apply --split cocofit0 ...              # GPU -> data/cache/learned/probe_own_<split>.npz
Ready-made COCO detectors are not used: train2017 holds most of our val2014 evaluation images.
"""
import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(ROOT), str(ROOT / "scripts")]
from claim_features import OUT, P, train_image  # noqa: E402
from universal import ahead, halves  # noqa: E402
from lcr import cache, chair, coco, config, data, naming  # noqa: E402

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def human(metric):
    """image id -> (boxes in 0-1, CHAIR object names) of train2014; crowd regions are marked with None."""
    dst = OUT / "train_boxes.json"
    if not dst.exists():
        raw = zipfile.ZipFile(coco.ROOT / "annotations_trainval2014.zip").read("annotations/instances_train2014.json"); d = json.loads(re.sub(rb'"segmentation":\s*(\[\[.*?\]\]|\{.*?\}),', b"", raw)); name = {c["id"]: metric.node[c["name"]] for c in d["categories"]}; size = {i["id"]: (i["width"], i["height"]) for i in d["images"]}; out = {}
        for a in d["annotations"]:
            W, H = size[a["image_id"]]; x, y, w, h = a["bbox"]; out.setdefault(f"train2014_{a['image_id']}", []).append([None if a["iscrowd"] else name[a["category_id"]], x / W, y / H, (x + w) / W, (y + h) / H])
        cache.save_json(out, dst)
    return cache.load_json(dst)


def iou(A, B):
    lo, hi = np.maximum(A[:, None, :2], B[None, :, :2]), np.minimum(A[:, None, 2:], B[None, :, 2:]); i = np.clip(hi - lo, 0, None).prod(-1); a = lambda X: np.clip(X[:, 2:] - X[:, :2], 0, None).prod(-1); return i / (a(A)[:, None] + a(B)[None] - i + 1e-9)


def label(boxes, gt, names, objectness, rng, n_bg=6):
    """(index of box, class) pairs: IoU >= 0.5 with a human box takes its name; boxes below 0.3 with every human box are background."""
    if not gt:
        return [(int(i), len(names)) for i in np.argsort(-objectness)[:2]]
    G = np.array([g[1:] for g in gt], np.float32); O = iou(np.asarray(boxes, np.float32), G); best, top = O.argmax(1), O.max(1); at = {n: k for k, n in enumerate(names)}; pos = [(int(i), at[gt[best[i]][0]]) for i in np.flatnonzero(top >= .5) if gt[best[i]][0] in at]
    by = {}
    for i, k in pos:
        by.setdefault(int(best[i]), []).append((top[i], i, k))
    pos = [(i, k) for v in by.values() for _, i, k in sorted(v, reverse=True)[:3]]; far = np.flatnonzero(top < .3); far = far[np.argsort(-objectness[far])][:30]; return pos + [(int(i), len(names)) for i in rng.permutation(far)[:n_bg]]


def extract(part, n, images, bs=8):
    dst = OUT / f"probe_{part}of{n}.npz"
    if dst.exists():
        return
    from lcr import check
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); names = sorted(set(metric.node.values())); H = human(metric); det = check.Detector(); rows = halves()[0][:images][part::n]; rng, E, Y, I = np.random.default_rng(part), [], [], []
    for b, (todo, ims) in enumerate(ahead(rows, train_image, bs)):
        for r, prop in zip(todo, det.proposals(ims)):
            for i, k in label(prop["boxes"], H.get(r["id"], []), names, np.asarray(prop["objectness"]), rng):
                E.append(np.asarray(prop["embeds"][i], np.float16)); Y.append(k); I.append(r["id"])
        if b % 100 == 0:
            print(b * bs, "/", len(rows), len(Y), flush=True)
    np.savez_compressed(dst, embeds=np.stack(E), y=np.array(Y), image=np.array(I), names=np.array(names)); print(dst.name, len(Y))


def train():
    Z = [np.load(f) for f in sorted(OUT.glob("probe_*of*.npz"))]; E, Y, I = (np.concatenate([z[k] for z in Z]) for k in ("embeds", "y", "image")); names = list(map(str, Z[0]["names"])); held = np.random.default_rng(9).random(len(np.unique(I))) < .15; held = held[np.unique(I, return_inverse=True)[1]]
    x, y = torch.tensor(E.astype(np.float32), device=dev), torch.tensor(Y, device=dev); mu, sd = x[~held].mean(0), x[~held].std(0) + 1e-6; x = (x - mu) / sd; best = None
    for wd in (1e-4, 1e-3, 1e-2):
        torch.manual_seed(0); m = torch.nn.Linear(x.shape[1], len(names) + 1).to(dev); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=wd); at = torch.tensor(np.flatnonzero(~held), device=dev)
        for ep in range(12):
            for g in opt.param_groups:
                g["lr"] = 2e-3 * (1 - ep / 12)
            for b in at[torch.randperm(len(at), device=dev)].split(2048):
                opt.zero_grad(); torch.nn.functional.cross_entropy(m(x[b]), y[b]).backward(); opt.step()
        with torch.no_grad():
            s = m(x[torch.tensor(held, device=dev)]); t = y[torch.tensor(held, device=dev)]; loss = float(torch.nn.functional.cross_entropy(s, t)); pos = t < len(names); acc = float((s.argmax(1) == t)[pos].float().mean()); named = float((s[pos][:, :-1].argmax(1) == t[pos]).float().mean())
        print("weight decay", wd, "loss", round(loss, 4), "right on objects", round(acc, 4), "right name", round(named, 4), flush=True)
        if best is None or loss < best[0]:
            best = (loss, wd, acc, named, {k: v.cpu().clone() for k, v in m.state_dict().items()})
    torch.save(dict(weight=best[4]["weight"], bias=best[4]["bias"], mu=mu.cpu(), sd=sd.cpu(), names=names), OUT / "probe.pt"); cache.save_json(dict(regions=len(Y), objects=int((Y < len(names)).sum()), images=len(np.unique(I)), held_out=dict(loss=best[0], weight_decay=best[1], right_on_objects=best[2], right_name=best[3])), HERE / "region_probe.json")


def log_probs(E, m):
    """Natural-log probabilities of every name and of background for region embeddings."""
    z = (torch.as_tensor(np.asarray(E, np.float32)) - m["mu"]) / m["sd"] @ m["weight"].T + m["bias"]; return torch.log_softmax(z, 1).numpy()


def apply(splits, bs=8):
    """Every proposal of every image of our splits, seen by both eyes: log-probabilities of the trained one, logits of the zero-shot queries. All comparisons are then made on identical boxes."""
    from lcr import check
    from lcr.region_evidence import proposal_logits
    config.require_frozen(*splits); coco.register(); m = torch.load(OUT / "probe.pt", map_location="cpu", weights_only=True); det = check.Detector(); names = list(m["names"]); q = det.text_embeddings([naming.WORD.get(n, n) for n in names])
    for s in splits:
        ids = sorted(r["id"] for r in cache.load_json(P / f"A_{s}_lcr4.json")); N, K = len(ids), config.TOP_PROPOSALS; box, eye, zero, obj = np.zeros((N, K, 4), np.float16), np.full((N, K, len(names) + 1), -np.inf, np.float16), np.full((N, K, len(names)), -np.inf, np.float16), np.zeros((N, K), np.float16); n = 0
        for todo, ims in ahead([dict(id=i) for i in ids], lambda r: data.load_image(r["id"]), bs):
            for prop in det.proposals(ims):
                k = len(prop["boxes"]); box[n, :k], eye[n, :k], zero[n, :k], obj[n, :k] = prop["boxes"], log_probs(prop["embeds"], m), proposal_logits(prop, q), prop["objectness"]; n += 1
        np.savez_compressed(OUT / f"probe_own_{s}.npz", names=np.array(names), ids=np.array(ids), box=box, eye=eye, zero=zero, objectness=obj); print(s, n, "images", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["extract", "train", "apply"]); ap.add_argument("--part", type=int, nargs=2, default=(0, 1)); ap.add_argument("--images", type=int, default=20000); ap.add_argument("--split", nargs="+"); a = ap.parse_args()
    extract(*a.part, a.images) if a.cmd == "extract" else train() if a.cmd == "train" else apply(a.split)
