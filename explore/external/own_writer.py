"""Each captioner writes its own repairs (protocol, "Her altyazıcı kendi onarımını yazsın").

    python explore/external/own_writer.py write git vitgpt2 blipl blip2      # GPU -> explore/combined/out/own_<name>.json: 10 beam captions and 50 samples per doubted image
    python explore/external/own_writer.py score                              # CPU -> own_writer.json and the texts for the blind judge
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import newcap as N      # also sets the import path
from lcr import cache, chair, coco, config, data

L, P, SPLITS = N.L, N.P, N.SPLITS; NAMES = dict(git="GIT", vitgpt2="ViT-GPT2", blipl="BLIP-large", blip2="BLIP-2")


def load(name, dev):
    """(pixels of images, model, tokenizer, number type)"""
    import torch
    import transformers as tf
    if name == "git":
        from drafts import MODEL
        proc = tf.AutoProcessor.from_pretrained(MODEL); return proc, tf.AutoModelForCausalLM.from_pretrained(MODEL).to(dev).eval(), proc.tokenizer, torch.float32
    repo, half = N.MODELS[name], torch.float16 if name == "blip2" else torch.float32
    if name == "vitgpt2":
        return tf.AutoImageProcessor.from_pretrained(repo), tf.VisionEncoderDecoderModel.from_pretrained(repo).to(dev).eval(), tf.AutoTokenizer.from_pretrained(repo), half
    proc, m = tf.AutoProcessor.from_pretrained(repo), (tf.Blip2ForConditionalGeneration if name == "blip2" else tf.BlipForConditionalGeneration).from_pretrained(repo, dtype=half)
    if name == "blip2":                                                   # as in newcap.py
        c = m.config; c.image_token_index = 50265 if c.image_token_index is None else c.image_token_index; c.text_config.bos_token_id = 2 if c.text_config.bos_token_id is None else c.text_config.bos_token_id
    return proc, m.to(dev).eval(), proc.tokenizer, half


def write(names):
    import torch
    from drafts import clean
    dev = config.device(); coco.register()
    for name in names:
        dst = L.OUT / f"own_{name}.json"
        if dst.exists():
            continue
        ids = [i for s in SPLITS for i in cache.load_json(L.OUT / f"sys_{s}-{name}.json")["doubted"]]; proc, m, tok, half = load(name, dev); out = {}
        with torch.no_grad():
            for n, i in enumerate(ids):
                px = proc(images=[data.load_image(i)], return_tensors="pt")["pixel_values"].to(dev, half); torch.manual_seed(415 + n)
                beam = m.generate(pixel_values=px, num_beams=10, num_return_sequences=10, max_new_tokens=30); g = m.generate(pixel_values=px.repeat_interleave(50, 0), do_sample=True, top_p=.9, max_new_tokens=30, return_dict_in_generate=True, output_scores=True); lp = m.compute_transition_scores(g.sequences, g.scores, normalize_logits=True); lp = torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp)).sum(1).tolist()
                q = {}
                for t, v in zip(tok.batch_decode(g.sequences, skip_special_tokens=True), lp):
                    q[clean(t)] = max(q.get(clean(t), -1e9), round(float(v), 3))
                out[i] = dict(beam=[clean(t) for t in tok.batch_decode(beam, skip_special_tokens=True)], sample=q)
        cache.save_json(out, dst); print(name, len(out), out[ids[0]]["beam"][:2], list(out[ids[0]]["sample"].items())[:2], flush=True); del m; torch.cuda.empty_cache()


def score():
    import eye_system as Y
    import lcr_rows as R
    import spelling
    coco.register(); metric, ev, B, words, O, T, pooled = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), L.ev(), Y.E.belief(), spelling.lexicon(), {}, {}, []
    said = lambda t: set(metric.mentions(t)) - {"orange"}
    for name, title in NAMES.items():
        S = [f"{s}-{name}" for s in SPLITS]; seen = {}
        for s in SPLITS:
            z = np.load(config.CACHE / "learned" / f"tag_{s}.npz"); nm = list(map(str, z["names"])); seen |= {str(i): dict(zip(nm, map(float, v))) for i, v in zip(z["ids"], z["logits"])}
        raw = {r["id"]: r["draft"] for s in S for r in cache.load_json(P / f"A_{s}_lcr4.json")}; now = {i: t for s in S for i, t in R.rows(s)["system"].items()}; D = {i: v for s in S for i, v in cache.load_json(L.OUT / f"sys_{s}.json")["doubted"].items()}; W = cache.load_json(L.OUT / f"own_{name}.json"); new, used = dict(now), 0
        for i, v in D.items():
            ok = lambda t: t and v["word"] not in said(t) and all(B(seen[i][o]) >= .5 for o in said(t)) and not Y.C.broken(t, raw[i]) and spelling.broken(t, words) is None; c = [Y.C.words(t) for t in W[i]["beam"] + sorted(W[i]["sample"], key=W[i]["sample"].get, reverse=True)]; best = next((t for t in c if ok(t)), None)
            if best:
                new[i] = best; used += 1
        man = {i: coco.row(i) for i in raw}; m = {k: ev(c, raw, man, metric) for k, c in (("now", now), ("own", new))}; K = np.random.default_rng(415).integers(0, len(raw), (2000, len(raw))); ci = lambda x: [round(float(x.mean()), 3), *np.quantile(x[K].mean(1), [.025, .975]).round(3).tolist()]; d = L.C.utility(m["own"]) - L.C.utility(m["now"]); pooled.append(d)
        O[title] = {k: dict(U=ci(L.C.utility(x)), CHAIR_i=round(float(100 * x[:, 2].sum() / x[:, 1].sum()), 2), removed=[int(x[:, 7].sum()), int(x[:, 8].sum())], added=[int(x[:, 9].sum()), int(x[:, 10].sum())], CIDEr=round(float(x[:, 0].mean()), 4)) for k, x in m.items()} | dict(doubted=len(D), own_used=used, U_own_minus_now=ci(d), CIDEr_own_minus_now=ci(m["own"][:, 0] - m["now"][:, 0])); [print(title, k, v) for k, v in O[title].items()]
        if name in ("blipl", "blip2"):
            T |= {f"{name}|{i}": dict(B0=Y.C.words(raw[i]), rerank=Y.C.words(now[i]), LCR=Y.C.words(new[i])) for i in D if Y.C.words(new[i]) != Y.C.words(now[i])}
    x = np.mean(pooled, 0); K = np.random.default_rng(415).integers(0, len(x), (2000, len(x))); O["mean U, own minus now"] = [round(float(x.mean()), 3), *np.quantile(x[K].mean(1), [.025, .975]).round(3).tolist()]; print("mean", O["mean U, own minus now"], "| for the judge", len(T)); cache.save_json(O, N.HERE / "own_writer.json"); cache.save_json(T, L.OUT / "final_texts_own.json")      # arms: B0 draft, rerank the system now, LCR the captioner's own repair


if __name__ == "__main__":
    write(sys.argv[2:]) if sys.argv[1] == "write" else score()
