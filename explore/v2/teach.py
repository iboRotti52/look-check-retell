"""Version two, part 3: the captioner learns from the witness (protocol, "İKİNCİ SÜRÜM"). No human label is used by the preference training.
    sample  [--part k/n]    our captioner writes 50 captions for each of the 3,000 images of half B -> output/witness/v2/teach_sample*.json     GPU
    ask     [--part k/n]    the witness reads the likeliest of them -> teach_ask*.json      GPU
    train   --how dpo|human [--beta B] [--lr R]     only the cross-attention of the decoder learns -> data/cache/ckpt/teach_<name>.pt      GPU
            dpo: believed above doubted captions of the same image; human (control): the same images and number of steps, human captions
    draft   --name NAME --splits validation cocodev0 cocodev1      beam drafts -> output/witness/v2/draft_<name>.json       GPU"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "explore/zoom", "explore/cem", "scripts", "")]
import witness_system as S  # noqa: E402

OUT, SURE, PAIRS, MOST = ROOT / "output/witness/v2", 1., 4, 12
merged = lambda n: {k: v for f in sorted(OUT.glob(f"{n}_[0-9]*.json")) for k, v in json.loads(f.read_text()).items()}


def pairs(lp, d):
    """(believed, doubted) captions of one image, at most PAIRS: for the likeliest doubted ones the believed caption that is nearest in length, then likeliest; no believed caption is used twice."""
    good, bad = [t for t in lp if d[t] < -SURE], sorted((t for t in lp if d[t] > SURE), key=lambda t: -lp[t]); out = []; n = lambda t: len(t.split())
    for b in bad[:PAIRS]:
        if good:
            g = min(good, key=lambda t: (abs(n(t) - n(b)), -lp[t])); good.remove(g); out.append((g, b))
    return out


def captioner(name=None):
    import torch
    from lcr import config
    from lcr.captioner import Captioner
    cap = Captioner(decoder_weights=str(config.CACHE / "ckpt/decoder_A.pt"))
    if name:
        cap.model.text_decoder.load_state_dict({k: v.float() for k, v in torch.load(config.CACHE / f"ckpt/teach_{name}.pt", map_location="cpu").items()}, strict=False)
    return cap


def embed(ids, dev):
    import torch
    from lcr import cache, data
    return torch.from_numpy(np.stack([np.asarray(cache.open_blip(data.parse_id(i)[0])[data.parse_id(i)[1]]) for i in ids])).float().to(dev)


def sample(a):
    import torch
    from claim_features import SAMPLING
    from draws import log_prob
    from lcr import claims, data
    cap = captioner(); ids = data.ids("B"); k, n = map(int, a.part.split("/")); norm = lambda t: " ".join(claims.words(t))

    def one(i):
        with torch.no_grad():
            full = embed([i], cap.dev); torch.manual_seed(415 + data.parse_id(i)[1]); enc = full.expand(50, -1, -1); beam = norm(cap.decode(cap.generate(full))[0])
            T = cap.decode(cap.model.text_decoder.generate(input_ids=torch.full((50, 1), cap.bos, device=cap.dev), encoder_hidden_states=enc, encoder_attention_mask=torch.ones(enc.shape[:2], dtype=torch.long, device=cap.dev), do_sample=True, max_new_tokens=30, min_new_tokens=5, eos_token_id=cap.sep, pad_token_id=cap.pad, **SAMPLING["n1"]))
        T = [t for t in dict.fromkeys([beam, *map(norm, T)]) if len(t.split()) >= 5]; lp = dict(zip(T, log_prob(cap, full, [claims.hyphen(t) + "." for t in T]))); keep = sorted(lp, key=lambda t: -lp[t])[:MOST]; return dict(beam=beam, lp={t: round(lp[t], 4) for t in dict.fromkeys([beam, *keep]) if t in lp})
    S.loop([(i, i) for i in ids[k::n]], OUT / f"teach_sample_{k}.json", lambda B: {i: one(i) for i, _ in B}, 8)


def ask(a):
    X = merged("teach_sample"); ids = sorted(X); k, n = map(int, a.part.split("/")); W, pic = S.Witness(), S.pictures(); D = [(f"{i}|{t}", i, t) for i in ids[k::n] for t in X[i]["lp"]]; S.loop(D, OUT / f"teach_ask_{k}.json", lambda B: dict(zip([b[0] for b in B], W.wrong([b[2] for b in B], [pic(b[1]) for b in B]))), 64)


def train(a):
    import copy

    import torch
    from lcr import claims, config, data
    torch.manual_seed(415); rng = np.random.default_rng(415); X, D = merged("teach_sample"), merged("teach_ask"); P = [(i, g, b) for i in sorted(X) for g, b in pairs(X[i]["lp"], {t: D[f"{i}|{t}"] for t in X[i]["lp"]})]; cap = captioner(); dec = cap.model.text_decoder; ref = copy.deepcopy(dec).eval(); name = a.name; steps = a.epochs * (len(P) // a.bs); print(len(P), "pairs from", len({p[0] for p in P}), "images,", steps, "steps", flush=True)
    learn = {k: p for k, p in dec.named_parameters() if "crossattention" in k}; [p.requires_grad_(True) for p in learn.values()]; opt = torch.optim.AdamW(learn.values(), lr=a.lr, weight_decay=.01); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=.1); txt = lambda t: claims.hyphen(t) + "."

    def logp(m, emb, T):
        ids, mask = (x.to(cap.dev) for x in cap.encode_captions(T))
        with torch.autocast("cuda", torch.bfloat16, enabled=cap.dev.type == "cuda"):
            lg = m(input_ids=ids, attention_mask=mask, encoder_hidden_states=emb, encoder_attention_mask=torch.ones(emb.shape[:2], dtype=torch.long, device=cap.dev)).logits
        lp = torch.log_softmax(lg[:, :-1].float(), -1).gather(-1, ids[:, 1:, None])[..., 0]; m_ = mask[:, 1:].float(); return (lp * m_).sum(1), m_.sum(1)
    log, step = [], 0; refs = {i: data.references(i) for i in X} if a.how == "human" else None; dec.eval()                  # dropout stays off: the two sides of a pair must differ by their words only
    for ep in range(a.epochs):
        o = rng.permutation(len(P))
        for s in range(0, len(o) - a.bs + 1, a.bs):
            B = [P[j] for j in o[s : s + a.bs]]; emb = embed([b[0] for b in B], cap.dev)
            if a.how == "human":
                w, n = logp(dec, emb, [refs[b[0]][int(rng.integers(5))] for b in B]); loss = -(w.sum() / n.sum()); right = float("nan")
            else:
                (w, n), (l, _) = logp(dec, emb, [txt(b[1]) for b in B]), logp(dec, emb, [txt(b[2]) for b in B])
                with torch.no_grad():
                    w0, l0 = logp(ref, emb, [txt(b[1]) for b in B])[0], logp(ref, emb, [txt(b[2]) for b in B])[0]
                z = (w - w0) - (l - l0); loss = -torch.nn.functional.logsigmoid(a.beta * z).mean(); right = float((w > l).float().mean())
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(learn.values(), 1.); opt.step(); sched.step(); step += 1; log.append((float(loss), right))
            if step % 50 == 0:
                print(step, *np.nanmean(log[-50:], 0).round(3), flush=True)
    torch.save({k: v.detach().half().cpu() for k, v in learn.items()}, config.CACHE / f"ckpt/teach_{name}.pt"); (OUT / f"teach_{name}.log.json").write_text(json.dumps(dict(args=vars(a), pairs=len(P), steps=step, log=log)))


def draft(a):
    import torch
    from lcr import claims, coco, config, data
    coco.register(); config.require_frozen(*a.splits); cap = captioner(None if a.name == "A" else a.name); R = {}; pic = S.pictures()
    for s in a.splits:
        ids = data.ids(s)
        for q in range(0, len(ids), 32):
            with torch.no_grad():
                R.update(zip(ids[q : q + 32], (" ".join(claims.words(t)) for t in cap.decode(cap.generate(cap.encode_images([pic(i) for i in ids[q : q + 32]]))))))
    (OUT / f"draft_{a.name}.json").write_text(json.dumps(R)); print(a.name, len(R), list(R.items())[:3])


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("step", choices=("sample", "ask", "train", "draft")); p.add_argument("--part", default="0/1"); p.add_argument("--how", default="dpo"); p.add_argument("--beta", type=float, default=.1); p.add_argument("--lr", type=float, default=1e-5); p.add_argument("--epochs", type=int, default=2); p.add_argument("--bs", type=int, default=16); p.add_argument("--name", default="dpo"); p.add_argument("--splits", nargs="+", default=["validation", "cocodev0", "cocodev1"]); a = p.parse_args(); OUT.mkdir(parents=True, exist_ok=True); globals()[a.step](a)
