"""B0 again, from BLIP with its right input word vectors; everything else as in scripts/03_finetune_decoder.py (half A, 3 epochs, best epoch by Flickr8k validation CIDEr, same seed, order, rate). GPU, about 6 minutes of training.

    python explore/roots/altyazici/refit.py train                    # -> data/cache/ckpt/decoder_A_in.pt, refit_log.json; resumes after the last finished epoch
    python explore/roots/altyazici/refit.py draft --arm rare cocofit0 cocofit1 cocofit2     # or --arm refit -> captions_<arm>_<split>.json, resumable
    python explore/roots/altyazici/refit.py score cocofit0 cocofit1 cocofit2     # CPU -> refit_score.json
    python explore/roots/altyazici/refit.py train --smoke            # Mac: 4 images, 1 step, last layer only, nothing saved
load(): the captioner for every later use; `Captioner(decoder_weights=...)` would tie the two matrices again and must not be used with this file.
Needs data/cache/blip/{train,validation}.f16.npy and blip-itm-base-coco (HF, 0.85 GB)."""
import argparse
import math

from embed import *

CKPT = config.CACHE / "ckpt/decoder_A_in.pt"


def right(src="itm"):
    """BLIP with separate input vectors, no fine-tuning."""
    from lcr.captioner import Captioner
    cap = untie(Captioner(), src); emb = cap.model.text_decoder.bert.embeddings; emb.word_embeddings = emb.word_embeddings.to(cap.dev); return cap


def load():
    import torch
    cap = right(); cap.model.text_decoder.load_state_dict(torch.load(CKPT, map_location="cpu")); d = cap.model.text_decoder; assert d.bert.embeddings.word_embeddings.weight is not d.cls.predictions.decoder.weight; return cap


def train(epochs=3, bs=32, lr=2e-5, smoke=False):
    import torch
    from lcr import metrics
    torch.manual_seed(config.SEED); rng = np.random.default_rng(config.SEED); cap = right(); dec = cap.model.text_decoder
    for n, p in dec.named_parameters():
        p.requires_grad_(not smoke or "layer.11" in n)
    ids = data.ids("A")[:4 if smoke else None]; val = data.ids("validation")[:4 if smoke else None]; refs = {i: data.references(i) for i in ids}; pairs = [(i, k) for i in ids for k in range(5)]; blip = lambda s: np.load(config.CACHE / f"blip/{s}.f16.npy", mmap_mode="r"); T, V = blip("train"), blip("validation"); emb = lambda M, q: torch.from_numpy(np.stack([np.asarray(M[data.parse_id(i)[1]]) for i in q])).float().to(cap.dev)
    opt = torch.optim.AdamW([p for p in dec.parameters() if p.requires_grad], lr=lr, weight_decay=.05); total = epochs * math.ceil(len(pairs) / bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=.05); log = dict(epochs=[], start="blip-image-captioning-base, input vectors of blip-itm-base-coco"); last, start = CKPT.with_suffix(".last"), 0
    if last.exists() and not smoke:
        S = torch.load(last, map_location="cpu", weights_only=False); dec.load_state_dict(S["dec"]); opt.load_state_dict(S["opt"]); sched.load_state_dict(S["sched"]); log, start = S["log"], S["epoch"]; [rng.permutation(len(pairs)) for _ in range(start)]
    for ep in range(start, epochs):
        dec.train(); order, run = rng.permutation(len(pairs)), []
        for s in range(0, len(order), bs):
            q = [pairs[j] for j in order[s:s + bs]]; ii, mask = cap.encode_captions([refs[i][k] for i, k in q]); loss = cap.decoder_forward(ii.to(cap.dev), mask.to(cap.dev), emb(T, [i for i, _ in q]), labels=True).loss; opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in dec.parameters() if p.requires_grad], 1.); opt.step(); sched.step(); run.append(loss.item())
            if len(run) % 100 == 0:
                print("epoch", ep + 1, "step", len(run), "loss", round(float(np.mean(run[-100:])), 3), flush=True)
        dec.eval(); gen = {i: t for s in range(0, len(val), 32) for i, t in zip(val[s:s + 32], cap.decode(cap.generate(emb(V, val[s:s + 32]))))}; sc = metrics.caption_scores(gen, {i: data.references(i) for i in val}); log["epochs"].append(dict(epoch=ep + 1, loss=float(np.mean(run)), **{k: float(sc[k]) for k in ("CIDEr", "BLEU-4")})); print(log["epochs"][-1], list(gen.values())[:3], flush=True)
        if smoke:
            break
        if log["epochs"][-1]["CIDEr"] >= max(e["CIDEr"] for e in log["epochs"]):
            torch.save(dec.state_dict(), CKPT)
        torch.save(dict(dec=dec.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), log=log, epoch=ep + 1), last); cache.save_json(log, HERE / "refit_log.json")


def rare():
    """No training: today's B0 with the right input vectors for the pieces the fine-tuning hardly met (embed.rare_only)."""
    from lcr.captioner import Captioner
    cap = rare_only(Captioner(decoder_weights=str(config.CACHE / "ckpt/decoder_A.pt"), dev=torch_cpu())); cap.dev = config.device(); cap.model.to(cap.dev); return cap


def torch_cpu():
    import torch
    return torch.device("cpu")


def draft(splits, arm, limit):
    cap = dict(refit=load, rare=rare)[arm]()
    for sp in splits:
        config.require_frozen(sp); dst = HERE / f"captions_{arm}_{sp}.json"; C = cache.load_json(dst) if dst.exists() else {}; todo = [i for i in data.ids(sp)[:limit] if i not in C]; todo and import_named().fetch(todo)
        for s in range(0, len(todo), 32):
            q = todo[s:s + 32]; C |= dict(zip(q, cap.decode(cap.generate(cap.encode_images([data.load_image(i) for i in q])))))
            if s // 32 % 10 == 0:
                cache.save_json(C, dst)
        cache.save_json(C, dst); print(sp, len(C), flush=True)


def score(splits):
    """All arms on whole splits: CIDEr, broken words, CHAIR_i, U against today's B0."""
    import eye_law as L
    import spelling
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); words, D, R = spelling.lexicon(), {i: t for i, t in drafts().items() if i.split("_")[0] in splits}, {}
    for arm in ("B0", "rare", "refit"):
        C = D if arm == "B0" else {i: t for sp in splits for f in [HERE / f"captions_{arm}_{sp}.json"] if f.exists() for i, t in cache.load_json(f).items()}
        if set(C) != set(D):
            print(arm, "incomplete", len(C)); continue
        W = lambda c: {i: L.C.words(t) for i, t in c.items()}; m = L.ev()(W(C), W(D), {i: coco.row(i) for i in D}, metric); s = m.sum(0); R[arm] = dict(CIDEr=float(m[:, 0].mean()), broken=sum(spelling.broken(t, words) is not None for t in C.values()), CHAIR_i=float(100 * s[2] / s[1]), recall=float(100 * s[5] / s[4]), U=float(L.C.utility(m).mean())); print(arm, R[arm])
    cache.save_json(R, HERE / "refit_score.json")


def import_named():
    import named
    return named


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train", "draft", "score"]); ap.add_argument("splits", nargs="*"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--arm", choices=["refit", "rare"], default="refit"); ap.add_argument("--limit", type=int); a = ap.parse_args(); coco.register(); train(smoke=a.smoke) if a.cmd == "train" else score(a.splits) if a.cmd == "score" else draft(a.splits, a.arm, a.limit)
