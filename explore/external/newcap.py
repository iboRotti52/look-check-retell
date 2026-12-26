"""Captioners the system has never met: what does it gain, and can it say so in advance without a label? (protocol, "Kuralın asıl sınavı", with the seeing Check)

    python explore/external/newcap.py write vitgpt2 blipl blip2     # GPU -> data/cache/pipeline/A_cocodev?-<name>_lcr4.json (id and draft)
    python explore/learned/eye_system.py --no-rand --stems cocodev0-vitgpt2 cocodev1-vitgpt2 ...
    python explore/external/newcap.py predict                       # reads no label -> newcap_predicted.json, written once
    python explore/external/newcap.py score                         # labels, only after predict -> newcap.json
The constants are those of cocofit (eye_law_parameters.json); nothing is refitted.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "learned"), str(HERE.parent / "combined"), str(ROOT), str(ROOT / "scripts")]
import eye_law as L  # noqa: E402
from lcr import cache, chair, coco, config, data  # noqa: E402

P, SPLITS = config.CACHE / "pipeline", ("cocodev0", "cocodev1")
MODELS = dict(vitgpt2="nlpconnect/vit-gpt2-image-captioning", blipl="Salesforce/blip-image-captioning-large", blip2="Salesforce/blip2-opt-2.7b-coco")
L.TAIL.update({m: f"-{m}" for m in MODELS})


def captions(name, ids, dev):
    import torch
    from drafts import clean
    import transformers as tf
    repo, half = MODELS[name], torch.float16 if name == "blip2" and dev.type == "cuda" else torch.float32
    if name == "vitgpt2":
        proc, tok, model, kw = tf.AutoImageProcessor.from_pretrained(repo), tf.AutoTokenizer.from_pretrained(repo), tf.VisionEncoderDecoderModel.from_pretrained(repo), dict(num_beams=4, max_length=16)
    else:
        cls = tf.Blip2ForConditionalGeneration if name == "blip2" else tf.BlipForConditionalGeneration
        proc, model, kw = tf.AutoProcessor.from_pretrained(repo), cls.from_pretrained(repo, dtype=half), dict(num_beams=5 if name == "blip2" else 3, max_new_tokens=30); tok = proc.tokenizer
    if name == "blip2":                                                   # the checkpoint's old config leaves two ids unset: the free row after OPT's 50,265 words marks the image, OPT starts with </s>
        c = model.config; c.image_token_index = 50265 if c.image_token_index is None else c.image_token_index; c.text_config.bos_token_id = 2 if c.text_config.bos_token_id is None else c.text_config.bos_token_id
    model, out, bs = model.to(dev).eval(), {}, 16
    with ThreadPoolExecutor(8) as ex, torch.no_grad():
        for s in range(0, len(ids), bs):
            part = ids[s:s + bs]; px = proc(images=list(ex.map(data.load_image, part)), return_tensors="pt")["pixel_values"].to(dev, half)
            out.update((i, clean(t)) for i, t in zip(part, tok.batch_decode(model.generate(pixel_values=px, **kw), skip_special_tokens=True)))
    del model; torch.cuda.empty_cache(); return out


def write(names):
    coco.register()
    for name in names:
        for s in SPLITS:
            dst = P / f"A_{s}-{name}_lcr4.json"
            if not dst.exists():
                text = captions(name, sorted(r["id"] for r in cache.load_json(P / f"A_{s}_lcr4.json")), config.device()); cache.save_json([dict(id=i, draft=t) for i, t in text.items()], dst); print(name, s, list(text.values())[:3], flush=True)


def expected():
    """{captioner: (images, judged words, doubted, U the eye expects)}; the eye's beliefs and two constants, no label."""
    K, out = cache.load_json(ROOT / "explore/learned/eye_law_parameters.json"), {}
    for m in MODELS:
        D = [cache.load_json(L.OUT / f"eye_{s}-{m}.json") for s in SPLITS]; J = {i: q for d in D for i, q in d["judged"].items()}; p = np.array([v["p"] for d in D for v in d["doubted"].values()]); beliefs = np.array([x for q in J.values() for _, x in q]); r = np.random.default_rng(416); u = lambda a, b: 100 * ((1 - p).sum() * a - p.sum() * b) / len(J)
        out[m] = dict(images=len(J), claims=len(beliefs), doubted=len(p), expected_wrong=round(float((1 - beliefs).sum()), 1), U=round(float(u(K["a"], K["b"])), 3), interval_of_the_constants=np.quantile([u(a, b) for a, b in zip(r.normal(K["a"], K["a_se"], 2000), r.normal(K["b"], K["b_se"], 2000))], [.025, .975]).round(3).tolist())
    return out


def predict():
    dst = HERE / "newcap_predicted.json"
    if dst.exists():
        raise SystemExit(f"{dst} exists: predictions are made once")
    R = expected(); cache.save_json(dict(R, order=sorted(R, key=lambda m: R[m]["U"])), dst); print(R)


def score():
    F = cache.load_json(HERE / "newcap_predicted.json"); assert {m: F[m] for m in MODELS} == expected(), "the predictions do not belong to these files"
    metric, ev, K, R = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), L.ev(), cache.load_json(ROOT / "explore/learned/eye_law_parameters.json"), {}; r = np.random.default_rng(416); A, B = r.normal(K["a"], K["a_se"], 2000), r.normal(K["b"], K["b_se"], 2000)
    for m in MODELS:
        drafts, J, new, word, truth = L.load("dev", m, metric); q, N, man = L.rates(J, word, truth), len(drafts), {i: coco.row(i) for i in drafts}; per = ev(drafts | new, drafts, man, metric); d, s, u = ev(drafts, drafts, man, metric).sum(0), per.sum(0), L.C.utility(per); boot = u[np.random.default_rng(415).integers(0, N, (2000, N))].mean(1); p = np.array([dict(J[i])[o] for i, o in word.items()])
        R[m] = dict(q, U=float(u.mean()), ci95=np.quantile(boot, [.025, .975]).round(3).tolist(), predicted=F[m]["U"], difference=np.quantile(boot - 100 * ((1 - p).sum() * A - p.sum() * B) / N, [.025, .975]).round(3).tolist(), expected_wrong=F[m]["expected_wrong"], CHAIR_i=[float(100 * d[2] / d[1]), float(100 * s[2] / s[1])], CIDEr=[float(d[0] / N), float(s[0] / N)], removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])]); print(m, {k: round(v, 3) if isinstance(v, float) else v for k, v in R[m].items()})
    R["covers"] = sum(R[m]["difference"][0] <= 0 <= R[m]["difference"][1] for m in MODELS); R["same order"] = sorted(MODELS, key=lambda m: R[m]["U"]) == F["order"]; R["mae"] = float(np.mean([abs(R[m]["U"] - R[m]["predicted"]) for m in MODELS])); R["mae_constant"] = float(np.mean([abs(R[m]["U"] - K["constant_U"]) for m in MODELS])); print({k: R[k] for k in ("covers", "same order", "mae", "mae_constant")}); cache.save_json(R, HERE / "newcap.json")


if __name__ == "__main__":
    coco.register(); write(sys.argv[2:]) if sys.argv[1] == "write" else dict(predict=predict, score=score)[sys.argv[1]]()
