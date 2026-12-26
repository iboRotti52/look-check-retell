"""Look closer: a square crop of a box, encoded by the same frozen BLIP, read next to (or instead of) the full image."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lcr import cache, claims, config, data, subtract, trust  # noqa: E402,F401
from lcr.vocab import CLASS_INDEX, CLASSES  # noqa: E402

P = config.CACHE / "pipeline"
OUT = Path(__file__).resolve().parent / "out"
MIN_PX, NEUTRAL = 96, "a photo of a"


def square(box, size, margin):
    """Pixel square (x0, y0, side) around a 0-1 box: inside the image where it fits, else centred over the short side."""
    W, H = size; x0, y0, x1, y1 = np.clip(box, 0, 1) * [W, H, W, H]
    side = min(max(MIN_PX, margin * max(x1 - x0, y1 - y0)), max(W, H))
    at = lambda c, L: (L - side) / 2 if side >= L else min(max(c - side / 2, 0), L - side)
    return at((x0 + x1) / 2, W), at((y0 + y1) / 2, H), side


def crop(im, sq):
    """The square as an image; what lies outside gets the mean colour."""
    x, y, s = (int(round(v)) for v in sq)
    if x >= 0 and y >= 0 and x + s <= im.width and y + s <= im.height:
        return im.crop((x, y, x + s, y + s))
    out = Image.new("RGB", (s, s), tuple(int(v) for v in np.asarray(im).reshape(-1, 3).mean(0)))
    out.paste(im, (-x, -y))
    return out


def overlap(a, b):
    """Share of square a covered by the equally large square b."""
    w, h = (max(0, min(a[i], b[i]) + a[2] - max(a[i], b[i])) for i in (0, 1))
    return w * h / a[2] ** 2


def elsewhere(box, size, margin, rng, n=256):
    """A box of the same size whose crop overlaps this box's crop least (random among the near-best places)."""
    box = np.clip(np.asarray(box, float), 0, 1); wh = box[2:] - box[:2]; ref = square(box, size, margin)
    xy = np.r_[rng.random((n, 2)), [[0, 0], [0, 1], [1, 0], [1, 1]]] * (1 - wh)
    b = np.c_[xy, xy + wh]; o = np.array([overlap(ref, square(v, size, margin)) for v in b])
    j = rng.choice(np.flatnonzero(o <= o.min() + .02))
    return b[j], float(o[j])


def boxes(row, claim, size, margin):
    """{view: box}; a view without a box is missing."""
    rng = np.random.default_rng([config.SEED, *row["id"].encode(), *claim["cls"].encode()])
    look = claim["rec_att"]["regions"][0]["box"]
    out, o = dict(look=look), None
    out["ctrl"], o = elsewhere(look, size, margin, rng)
    other = [c["rec_att"]["regions"][0]["box"] for c in row["claims"] if c["cls"] != claim["cls"] and c["rec_att"].get("regions")]
    if other:
        out["other"] = other[int(rng.integers(len(other)))]
    if (claim.get("rec_det") or {}).get("box"):
        out["det"] = claim["rec_det"]["box"]
    return {k: np.asarray(v, float) for k, v in out.items()}, o


class Vocabulary:
    """First word pieces of all classes, for the share of a word among the objects the captioner could have named."""
    def __init__(self, cap):
        first = lambda w: cap.tok("t - shirt" if w == "tshirt" else w, add_special_tokens=False)["input_ids"][0]
        self.of = np.array([first(c) for c in CLASSES])
        self.tokens = np.unique(self.of)

    def share(self, lp_word, lp_tokens, token):
        """log p(word) - log(p(word) + p(first pieces of the other classes)). lp_tokens: (..., len(self.tokens))"""
        rest = np.where(self.tokens == token, -np.inf, lp_tokens)
        return lp_word - np.logaddexp(lp_word, np.logaddexp.reduce(rest, -1))


@torch.no_grad()
def encode(cap, images, bs=32):
    out = []
    for s in range(0, len(images), bs):
        px = cap.processor(images=images[s:s + bs], return_tensors="pt")["pixel_values"].to(cap.dev)
        with torch.autocast(cap.dev.type, torch.float16, enabled=cap.dev.type == "cuda"):
            out.append(cap.model.vision_model(pixel_values=px)[0].float())
    return torch.cat(out)


@torch.no_grad()
def next_logprobs(cap, embs, prefixes, bs=32):
    """log-probabilities of the next token after each prefix (token ids with BOS). embs: list of (N_i, 768); lengths may differ."""
    out, order = [None] * len(embs), sorted(range(len(embs)), key=lambda j: embs[j].shape[0])
    s = 0
    while s < len(order):
        n = embs[order[s]].shape[0]
        js = [j for j in order[s:s + bs] if embs[j].shape[0] == n]; s += len(js)
        L = max(len(prefixes[j]) for j in js)
        ids = torch.full((len(js), L), cap.pad, dtype=torch.long); mask = torch.zeros_like(ids)
        for k, j in enumerate(js):
            ids[k, :len(prefixes[j])] = torch.as_tensor(prefixes[j]); mask[k, :len(prefixes[j])] = 1
        with torch.autocast(cap.dev.type, torch.float16, enabled=cap.dev.type == "cuda"):
            lg = cap.decoder_forward(ids.to(cap.dev), mask.to(cap.dev), torch.stack([embs[j] for j in js])).logits
        lp = torch.log_softmax(lg[torch.arange(len(js)), torch.tensor([len(prefixes[j]) - 1 for j in js])].float(), -1).cpu().numpy()
        for k, j in enumerate(js):
            out[j] = lp[k]
    return out


def probe(cap, voc, items, margin, whole=False, bs=32, keep=None):
    """items: [(row, claim, image, full-image states)]. -> one dict per item with log-probabilities under every view.

    joint: draft prefix, full + crop. crop: draft prefix, crop only. neutral: 'a photo of a', crop only. Each is
    [log p(word), log p(first pieces of voc.tokens)...]; 'full' is the same without a crop.
    keep: a list that receives {view: crop states} per item.
    """
    ims, where, jobs = [], [], []
    for n, (row, c, im, emb) in enumerate(items):
        bx, o = boxes(row, c, im.size, margin)
        views = {k: square(b, im.size, margin) for k, b in bx.items()}
        if whole:
            views["whole"] = square([0, 0, 1, 1], im.size, 1.)
        ids, _ = cap.encode_captions([row["draft"]]); ids = ids[0].tolist()
        w, h = bx["look"][2:] - bx["look"][:2]
        jobs.append(dict(id=row["id"], cls=c["cls"], token=ids[c["pos"]], prefix=ids[:c["pos"]], overlap=o, area=float(w * h),
                         zoom=float(max(im.size) / views["look"][2])))
        for k, q in views.items():
            ims.append(crop(im, q)); where.append((n, k))
    states = encode(cap, ims, bs)
    if keep is not None:
        keep += [{} for _ in items]
        for (n, k), z in zip(where, states):
            keep[n][k] = z
    neutral = [cap.bos, *cap.tok(NEUTRAL, add_special_tokens=False)["input_ids"]]
    E, pre, key = [], [], []
    for n, (_, _, _, emb) in enumerate(items):
        E += [emb, emb]; pre += [jobs[n]["prefix"], neutral]; key += [(n, "full", "draft"), (n, "full", "neutral")]
    for (n, k), z in zip(where, states):
        E += [torch.cat([items[n][3], z]), z, z]; pre += [jobs[n]["prefix"], jobs[n]["prefix"], neutral]
        key += [(n, k, "joint"), (n, k, "crop"), (n, k, "neutral")]
    for j, lp in zip(key, next_logprobs(cap, E, pre, bs)):
        jobs[j[0]].setdefault("lp", {})[f"{j[1]}/{j[2]}"] = np.r_[lp[jobs[j[0]]["token"]], lp[voc.tokens]].astype(np.float32)
    for j in jobs:
        del j["prefix"]
    return jobs
