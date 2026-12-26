"""The seeing Check: "is this object in the image?", learned directly from human labels of COCO train2014 (protocol, "Bakan göz").

    python explore/learned/tagger.py train [--epochs 2 --bs 24]       # GPU -> data/cache/learned/tagger.pt; resumes from tagger_state.pt
    python explore/learned/tagger.py apply --split cocofit0 ...        # -> data/cache/learned/tag_<split>.npz (logits of 80 objects per image, mean of the image and its mirror)
SigLIP 2 image encoder (WebLI web pairs, no COCO labels) with low-rank updates in its last layers; one query per object attends to the patches.
Truth as in CHAIR: boxes or human captions name the object. 4,000 train2014 images are held out for the model's own validation; no image of val2014 is seen in training.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "scripts")]
from lcr import cache, chair, coco, config, data  # noqa: E402

BACKBONE, REVISION, OUT, IMAGES, HELD = "google/siglip2-so400m-patch16-512", "ceea1cba8130d8271436da4828633198c176a775", config.CACHE / "learned", 82783, 4000
LAYERS, RANK, WIDTH = 14, 32, 512


class Low(nn.Module):
    """A frozen linear layer with a trained low-rank update."""
    def __init__(self, base, rank):
        super().__init__(); self.base = base; self.a = nn.Linear(base.in_features, rank, bias=False); self.b = nn.Linear(rank, base.out_features, bias=False); nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x))


class Tagger(nn.Module):
    def __init__(self, vision, classes, layers=LAYERS, rank=RANK, width=WIDTH):
        super().__init__(); self.vision = vision.requires_grad_(False); d = vision.config.hidden_size; body = getattr(vision, "vision_model", vision)
        for block in body.encoder.layers[-layers:]:
            for holder, names in ((block.self_attn, ("q_proj", "k_proj", "v_proj", "out_proj")), (block.mlp, ("fc1", "fc2"))):
                for n in names:
                    setattr(holder, n, Low(getattr(holder, n), rank))
        self.norm, self.key, self.value = nn.LayerNorm(d), nn.Linear(d, width), nn.Linear(d, width); self.query = nn.Parameter(torch.randn(classes, width) * width ** -.5); self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)); self.weight = nn.Parameter(torch.randn(classes, width) * width ** -.5); self.bias = nn.Parameter(torch.full((classes,), -3.))

    def forward(self, x, maps=False):
        t = self.norm(self.vision(pixel_values=x).last_hidden_state); B, H = len(t), 8; split = lambda z: z.unflatten(-1, (H, -1)).transpose(-3, -2)
        q, k, v = split(self.query).expand(B, -1, -1, -1), split(self.key(t)), split(self.value(t)); o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2); o = o + self.mlp(o); s = (o * self.weight).sum(-1) + self.bias
        return (s, (q @ k.transpose(-1, -2) / q.shape[-1] ** .5).softmax(-1).mean(1)) if maps else s

    def trained(self):
        return {n: p for n, p in self.named_parameters() if p.requires_grad}


def build():
    from transformers import SiglipVisionModel
    torch.manual_seed(415); return Tagger(SiglipVisionModel.from_pretrained(BACKBONE, revision=REVISION), 80)


def names(metric):
    return sorted(set(metric.node.values()))


def pixels(im, size, rng=None):
    """An image as the encoder expects it; in training half of the images are cropped to 70-100% and half are mirrored."""
    from PIL import Image
    if rng is not None and rng.random() < .5:
        W, H = im.size; a = rng.uniform(.7, 1) ** .5; w, h = int(W * a), int(H * a); x, y = rng.integers(0, W - w + 1), rng.integers(0, H - h + 1); im = im.crop((x, y, x + w, y + h))
    a = np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC), np.float32) / 127.5 - 1
    return torch.from_numpy((a[:, ::-1] if rng is not None and rng.random() < .5 else a).transpose(2, 0, 1).copy())


class Images(torch.utils.data.Dataset):
    def __init__(self, rows, load, size, Y=None, seed=None):
        self.rows, self.load, self.size, self.Y, self.seed = rows, load, size, Y, seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, n):
        x = pixels(self.load(self.rows[n]), self.size, None if self.seed is None else np.random.default_rng([self.seed, n])); return (x, torch.from_numpy(self.Y[n])) if self.Y is not None else x


def average_precision(s, y):
    o = np.argsort(-s, kind="stable"); y = y[o]; return float((np.cumsum(y) / np.arange(1, len(y) + 1))[y].mean()) if y.any() else np.nan


def rows_and_labels(metric):
    """(training rows, labels, held-out rows, labels); the split is fixed."""
    from claim_features import train_manifest
    rows = train_manifest(IMAGES); cls = names(metric); at = {c: k for k, c in enumerate(cls)}; Y = np.zeros((len(rows), len(cls)), np.float32)
    for n, r in enumerate(rows):
        Y[n, [at[c] for c in metric.ground_truth(r["objects"], r["captions"])]] = 1
    o = np.random.default_rng(2026).permutation(len(rows)); held, fit = np.sort(o[:HELD]), np.sort(o[HELD:]); return [rows[i] for i in fit], Y[fit], [rows[i] for i in held], Y[held]


@torch.no_grad()
def predict(model, loader, dev, mirror=False):
    model.eval(); out = []
    for x in loader:
        x = (x[0] if isinstance(x, (list, tuple)) else x).to(dev, non_blocking=True)
        with torch.autocast(dev.type, torch.bfloat16):
            s = model(x).float(); s = (s + model(x.flip(-1)).float()) / 2 if mirror else s
        out.append(s.cpu())
    return torch.cat(out).numpy()


def train(epochs, bs, workers, lr):
    from claim_features import train_image
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); fit, Y, held, Yh = rows_and_labels(metric); dev = config.device(); model = build().to(dev); size = model.vision.config.image_size; P = model.trained(); low = [p for n, p in P.items() if n.startswith("vision.")]; head = [p for n, p in P.items() if not n.startswith("vision.")]
    print(len(fit), "images,", round(sum(p.numel() for p in P.values()) / 1e6, 1), "M trained parameters", flush=True); opt = torch.optim.AdamW([dict(params=low, lr=lr), dict(params=head, lr=1.5 * lr)], weight_decay=.02); per = len(fit) // bs; total = epochs * per; warm = min(500, total // 10 + 1); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (.5 + .5 * math.cos(math.pi * min(1, s / total))) + 1e-3)
    state, step = OUT / "tagger_state.pt", 0
    if state.exists():
        z = torch.load(state, map_location="cpu", weights_only=True); model.load_state_dict(z["model"], strict=False); opt.load_state_dict(z["opt"]); sched.load_state_dict(z["sched"]); step = z["step"]; print("resumed at step", step, flush=True)
    save = lambda: (torch.save(dict(model={n: p.detach().cpu() for n, p in P.items()}, opt=opt.state_dict(), sched=sched.state_dict(), step=step), OUT / "tagger_state.part"), (OUT / "tagger_state.part").rename(state)); t0, run, report = time.time(), [], []
    for e in range(step // per, epochs):
        order = np.random.default_rng([415, e]).permutation(len(fit))[(step - e * per) * bs:per * bs]; loader = torch.utils.data.DataLoader(torch.utils.data.Subset(Images(fit, train_image, size, Y, seed=e), order.tolist()), bs, num_workers=workers, pin_memory=True, drop_last=True, persistent_workers=False); model.train()
        for x, y in loader:
            with torch.autocast(dev.type, torch.bfloat16):
                s = model(x.to(dev, non_blocking=True))
            loss = F.binary_cross_entropy_with_logits(s.float(), y.to(dev)); opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(P.values(), 1.); opt.step(); sched.step(); step += 1; run.append(loss.item())
            if step % 100 == 0:
                print(f"step {step}/{total} loss {np.mean(run[-100:]):.4f} {100 * bs / (time.time() - t0):.0f} img/s", flush=True); t0 = time.time()
            if step % 800 == 0:
                save(); t0 = time.time()
        s = predict(model, torch.utils.data.DataLoader(Images(held, train_image, size), 2 * bs, num_workers=workers), dev); ap = [average_precision(s[:, k], Yh[:, k] > 0) for k in range(Y.shape[1])]; report.append(dict(epoch=e + 1, mAP=float(np.nanmean(ap)), log_loss=float(F.binary_cross_entropy_with_logits(torch.tensor(s), torch.tensor(Yh))))); print("held-out train2014:", report[-1], flush=True); save()
        torch.save(dict(model={n: p.detach().half().cpu() for n, p in P.items()}, names=names(metric), backbone=BACKBONE, report=report, AP=dict(zip(names(metric), ap))), OUT / "tagger.pt"); t0 = time.time()
    cache.save_json(report, HERE / "tagger_report.json")


def load(dev):
    z = torch.load(OUT / "tagger.pt", map_location="cpu", weights_only=True); model = build(); miss = model.load_state_dict({n: p.float() for n, p in z["model"].items()}, strict=False); assert not miss.unexpected_keys and set(z["model"]) == set(model.trained()); return model.to(dev).eval(), z["names"]


def apply(splits, bs, workers):
    config.require_frozen(*splits); dev = config.device(); model, cls = load(dev)
    for s in splits:
        ids = sorted(r["id"] for r in cache.load_json(config.CACHE / "pipeline" / f"A_{s}_lcr4.json")); logits = predict(model, torch.utils.data.DataLoader(Images(ids, data.load_image, model.vision.config.image_size), bs, num_workers=workers), dev, mirror=True); np.savez_compressed(OUT / f"tag_{s}.npz", ids=np.array(ids), names=np.array(cls), logits=logits.astype(np.float32)); print(s, logits.shape, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train", "apply"]); ap.add_argument("--split", nargs="+"); ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--bs", type=int, default=24); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--lr", type=float, default=2e-4); a = ap.parse_args(); coco.register()
    train(a.epochs, a.bs, a.workers, a.lr) if a.cmd == "train" else apply(a.split, 2 * a.bs, a.workers)
