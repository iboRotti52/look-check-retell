"""Which question should a word eye learn for actions? A pilot with frozen BLIP image features and the human captions of about 2,000 cocofit images outside the exam.

    python explore/roots/eylem_sayi/verbs.py features     # vision encoder only (0.35 GB), stops after 45 s, run again until done
    python explore/roots/eylem_sayi/verbs.py exam         # CPU -> verbs.json
"""
import sys
import time
from collections import Counter

import numpy as np

import signals as S
import words as W
from sheets import SCRATCH
from lcr import cache, coco, config, data

FEAT = SCRATCH / "blip_feat.npz"
BODY = "stand sit lay ride walk run jump leap ski snowboard surf kitesurf parasail windsurf skateboard skate swim climb fly drive park land sleep perch lean slide crouch kneel hang fall".split()
HANDS = "eat drink smoke read cook cut brush talk throw catch hit swing hold carry pet feed push pull play type write paint wash clean shop graze look".split()


def rivals(v):
    """Verbs that people would write instead of v: other states of the body or other doings of the hands, no kin."""
    return {u for u in (BODY if v in BODY else HANDS) if u not in S.kin(v)}


def features():
    import torch
    from transformers import BlipForConditionalGeneration, BlipProcessor
    t0 = time.time(); ids = [i for k in range(3) for n in range(1000) if (coco.IMAGES / coco.row(i := f"cocofit{k}_{n:04d}")["file"]).exists()]; old = dict(np.load(FEAT)) if FEAT.exists() else {}; todo = [i for i in ids if i not in old]; print(len(todo), "to do"); dev = config.device(); v = BlipForConditionalGeneration.from_pretrained(config.BLIP_NAME).vision_model.to(dev).eval(); p = BlipProcessor.from_pretrained(config.BLIP_NAME)
    with torch.no_grad():
        for b in range(0, len(todo), 8):
            x = v(pixel_values=p(images=[data.load_image(i) for i in todo[b:b + 8]], return_tensors="pt")["pixel_values"].to(dev))[0].float(); g = x[:, 1:].unflatten(1, (24, 24)); q = torch.cat([x[:, 0], g.mean((1, 2)), g.amax((1, 2))], 1).cpu().numpy().astype(np.float16); old |= dict(zip(todo[b:b + 8], q))
            if time.time() - t0 > 48:
                break
    np.savez(FEAT, **old); print(len(old), "of", len(ids), "done")


def fit(X, Y, M, l2, steps=400):
    """Linear probe for all verbs with a weight per cell (0: not a negative)."""
    import torch
    X, Y, M = (torch.tensor(np.asarray(a), dtype=torch.float32) for a in (X, Y, M)); base = (Y * M).sum(0) / M.sum(0); w = torch.zeros(X.shape[1], Y.shape[1], requires_grad=True); b = torch.logit(base.clamp(1e-3, .999)).clone().requires_grad_(True); o = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def f():
        o.zero_grad(); l = (torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, Y, reduction="none") * M).sum(0).div(M.sum(0)).sum() + l2 * w.square().sum(); l.backward(); return l
    o.step(f); return w.detach().numpy(), b.detach().numpy()


def exam():
    E = [e for e in cache.load_json(S.HERE_JSON)["items"] if e["label"] != "unclear" and e["kind"] == "action"]; seen = {e["image"] for e in cache.load_json(S.HERE_JSON)["items"]}; z = np.load(FEAT); ids = [i for i in z.files if i not in seen]; say = {i: [{a["lemma"] for a in W.actions(t)} for t in coco.row(i)["captions"]] for i in z.files}; total = Counter(v for i in ids for q in say[i] for v in q); vocab = [v for v, n in total.most_common() if n >= 20]; at = {v: k for k, v in enumerate(vocab)}
    X = np.array([z[i] for i in ids], np.float32); mu, sd = X.mean(0), X.std(0) + 1e-3; X = (X - mu) / sd / X.shape[1] ** .5; share = np.array([[np.mean([v in q for q in say[i]]) for v in vocab] for i in ids]); kin = np.array([[np.mean([bool(S.kin(v) & q) for q in say[i]]) for v in vocab] for i in ids]); rival = np.array([[np.mean([bool(rivals(v) & q) and not S.kin(v) & q for q in say[i]]) for v in vocab] for i in ids])
    lem = [W.lemma(e["word"]) for e in E]; keep = [n for n, v in enumerate(lem) if v in at]; E = [E[n] for n in keep]; lem = [lem[n] for n in keep]; y = [e["label"] == "right" for e in E]; img = [e["image"] for e in E]; Z = (np.array([z[i] for i in img], np.float32) - mu) / sd / X.shape[1] ** .5; R = {}; print(len(ids), "images,", len(vocab), "verbs,", len(E), "exam actions with a known verb")
    one = np.ones_like(share)
    forms = {"a. said or not (every silence is a negative)": (share, one), "b. said by anyone": ((share > 0) * 1., one), "c. kin counts as said": (kin, one), "d. silence is a negative only if a rival is said": (kin / np.maximum(kin + rival, 1e-6), (kin + rival > 0) * (kin + rival))}
    hum = lambda n, v: np.mean([bool(S.kin(v) & q) for q in say[img[n]]]); S.show("limit: the five humans of the picture (kin)", [hum(n, v) for n, v in enumerate(lem)], y, img, R)
    keep = {}
    for l2 in (.0001, .0003, .001, .003):
        for name, (Y, M) in forms.items():
            w, b = fit(X, Y, M, l2); s = Z @ w + b; keep[name[0], l2] = np.array([s[n, at[v]] for n, v in enumerate(lem)]); own = np.array([s[n, at[v]] for n, v in enumerate(lem)]); S.show(f"{name} | l2 {l2} | own score", own, y, img, R)
            if name[0] in "ac" and l2 == .0003:
                S.show(f"{name} | l2 {l2} | minus the best rival", [own[n] - max(s[n, at[u]] for u in rivals(v) if u in at) for n, v in enumerate(lem)], y, img, R)
    for f in 'ad':
        o = np.argsort(keep[f, .0003]); [S.flag(f"{f}: the {n} least believed", np.isin(np.arange(len(o)), o[:n]), y, R) for n in (10, 15, 20, 30)]
    u = np.unique(img); where = {i: np.flatnonzero(np.array(img) == i) for i in u}; r = np.random.default_rng(415); draws = [np.concatenate([where[i] for i in r.choice(u, len(u))]) for _ in range(1000)]; Y = np.array(y); mean = lambda f, k: np.mean([S.auroc(keep[f, l][k], Y[k]) for l in (.0001, .0003, .001, .003)])
    for f in "abc":
        d = [mean("d", k) - mean(f, k) for k in draws]; R[f"d - {f}, mean over l2"] = [round(float(mean("d", np.arange(len(Y))) - mean(f, np.arange(len(Y)))), 3), *np.quantile(d, [.025, .975]).round(3).tolist()]; print(f"d - {f}", R[f"d - {f}, mean over l2"])
    cache.save_json(R, S.HERE_JSON.parent / "verbs.json")


if __name__ == "__main__":
    coco.register(); dict(features=features, exam=exam)[sys.argv[1]]()
