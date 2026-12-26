"""The plain chain with a ready-made witness as Check (protocol, "Hazır tanıklı düz zincir").

    Check    a frozen vision-language model that was never tuned here reads the caption with the picture: is every detail right?  (P(No) > P(Yes): doubt)
             and says which word it would change
    Look     the place that our captioner's attention gives for that word
    Retell   our own captioner writes: the caption again from that word on with a close look at Look's place, and its 50 own captions
             of these, the witness must believe every detail (P(Yes) > P(No)); the one that our captioner finds best is taken; none: the draft stays

    python witness_system.py doubt | write | believe | direct [--part k/n]     GPU, resumes: output/witness/chain/*.json
rows(name): CPU. Items: output/witness/chain/items.json = {name: {image: caption}}."""
import argparse
import difflib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(ROOT / "explore/combined"), str(ROOT / "explore/zoom"), str(ROOT / "explore/cem"), str(ROOT)]
OUT, MODEL, REVISION, MOST = ROOT / "output/witness/chain", "Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", 24
WHOLE = 'Caption: "{t}"\nLook at the picture carefully. Is every detail of this caption correct: the objects, the action, the number of things, the colours, and who is doing what? Answer with one word, Yes or No.'
REPAIR = 'Caption: "{t}"\nIf anything in this caption is wrong for the picture, rewrite it, changing as few words as possible so that it becomes correct. If nothing is wrong, repeat it exactly. Do not add new details. Write only the caption.'
DIRECT = "Describe this picture in one short, plain sentence of about ten words. Write only the sentence."
load = lambda f: json.loads(f.read_text()) if f.exists() else {}


def save(d, f):
    f.with_suffix(".tmp").write_text(json.dumps(d)); f.with_suffix(".tmp").rename(f)


def changed(ws, new):
    """Index of the first word of ws that the witness would change (an insertion: the word before it), None if there is none."""
    for op, a, _, _, _ in difflib.SequenceMatcher(None, ws, new, autojunk=False).get_opcodes():
        if op != "equal":
            return min(max(a - (op == "insert"), 0), len(ws) - 1)


class Witness:
    def __init__(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch; self.P = AutoProcessor.from_pretrained(MODEL, revision=REVISION, padding_side="left"); self.m = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="cuda").eval(); T = self.P.tokenizer
        self.yes, self.no = ([T.encode(w, add_special_tokens=False)[0] for w in q] for q in (("Yes", "yes"), ("No", "no"))); assert not set(self.yes) & set(self.no)

    def batch(self, texts, pics):
        M = [[dict(role="user", content=[dict(type="image", image=p), dict(type="text", text=t)])] for t, p in zip(texts, pics)]
        return self.P.apply_chat_template(M, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", processor_kwargs=dict(padding=True)).to("cuda")

    def wrong(self, texts, pics):
        """log P(No) - log P(Yes) for each caption"""
        with self.torch.no_grad():
            lp = self.m(**self.batch([WHOLE.format(t=t) for t in texts], pics), logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
        return (lp[:, self.no].logsumexp(1) - lp[:, self.yes].logsumexp(1)).tolist()

    def say(self, prompts, pics, most=48):
        with self.torch.no_grad():
            x = self.batch(prompts, pics); g = self.m.generate(**x, max_new_tokens=most, do_sample=False)
        return [t.strip() for t in self.P.tokenizer.batch_decode(g[:, x["input_ids"].shape[1] :], skip_special_tokens=True)]


def pictures():
    from functools import lru_cache

    from lcr import coco, data
    coco.register(); return lru_cache(256)(lambda i: data.load_image(i).convert("RGB"))


def part(D, a):
    k, n = map(int, a.part.split("/")); return D[k::n], f"_{k}" if n > 1 else ""


def merged(name):
    return {k: v for f in sorted(OUT.glob(f"{name}*.json")) for k, v in load(f).items()}


def pairs():
    return sorted({(i, t) for c in load(OUT / "items.json").values() for i, t in c.items()})


def loop(D, f, step, bs):
    """bs: the batch for a GPU with at least 30 GB; half of it on a smaller one"""
    import torch
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 30e9:
        bs = max(bs // 2, 1)
    done = load(f); D = [d for d in D if d[0] not in done]
    for s in range(0, len(D), bs):
        done.update(step(D[s : s + bs]))
        if s // bs % 25 == 0 or s + bs >= len(D):
            save(done, f); print(len(done), "of", len(done) + max(len(D) - s - bs, 0), flush=True)


def doubt(a):
    W, pic = Witness(), pictures(); D, x = part([(f"{i}|{t}", i, t) for i, t in pairs()], a)

    def step(B):
        P = [pic(i) for _, i, _ in B]; return {k: dict(wrong=w, repair=r) for (k, *_), w, r in zip(B, W.wrong([t for *_, t in B], P), W.say([REPAIR.format(t=t) for *_, t in B], P))}
    loop(D, OUT / f"doubt{x}.json", step, 32)


def write(a):
    import torch
    import zoomed as Z
    from claim_features import SAMPLING
    from draws import log_prob

    import eye_system as Y
    from lcr import claims, coco, look, look_v4
    from lcr.region_evidence import candidates
    coco.register(); W = Y.Writer(); cap, C = W.cap, Y.C; Q = merged("doubt"); D, x = part([(k, *k.split("|", 1)) for k, v in sorted(Q.items()) if v["wrong"] > 0], a)

    @torch.no_grad()
    def one(k, i, t):
        im, full = W.image(i); ws = claims.words(t); at = changed(ws, claims.words(Q[k]["repair"])); e, box = dict(re_look="", re_else=""), None
        if at is not None:
            ids, mask = cap.encode_captions([claims.hyphen(t) + "."]); attn, _ = cap.cross_attention(full, ids.to(cap.dev)); words, pos = cap.word_alignment(ids[0])
            if words == ws:
                prop = W.X.det.proposals([im])[0]; m = look.smooth_map(look_v4.attention_map(attn[0], pos[at], int(mask.sum()) - 1, W.X.heads), W.X.sigma); top, _ = candidates(m, prop, "thing", W.rule)
                if len(top):
                    box = [float(v) for v in prop["boxes"][top[0]]]; view = Z.boxes(dict(id=i, claims=[]), dict(cls="thing", rec_att=dict(regions=[dict(box=box)])), im.size, Z.MARGIN)[0]; pre = [cap.bos, *cap.tok(claims.hyphen(" ".join(ws[:at])), add_special_tokens=False)["input_ids"]]
                    for name, v in (("re_look", "look"), ("re_else", "ctrl")):
                        if v in view:
                            e[name] = C.words(Z.finish(cap, torch.cat([full, Z.encode(cap, [Z.crop(im, Z.square(view[v], im.size, Z.MARGIN))]).float()], 1), [pre])[0])
        n = W.R.DRAWS; torch.manual_seed(W.R.seed(i)); enc = full.repeat_interleave(n, 0)
        seq = cap.model.text_decoder.generate(input_ids=torch.full((n, 1), cap.bos, dtype=torch.long, device=cap.dev), encoder_hidden_states=enc, encoder_attention_mask=torch.ones(enc.shape[:2], dtype=torch.long, device=cap.dev), do_sample=True, max_new_tokens=30, min_new_tokens=5, eos_token_id=cap.sep, pad_token_id=cap.pad, **SAMPLING["n1"])
        own = [q for q in dict.fromkeys(C.words(q) for q in cap.decode(seq)) if q and q != t]; T = [q for q in dict.fromkeys([*own, *e.values()]) if q and q != t]; lp = log_prob(cap, full, [claims.hyphen(q) + "." for q in T]) if T else []
        return dict(at=at, box=box, edits=e, own=own, lp={q: round(float(v), 4) for q, v in zip(T, lp)})
    loop(D, OUT / f"write{x}.json", lambda B: {k: one(k, i, t) for k, i, t in B}, 4)


def sampled(v):
    """The likeliest MOST of the captioner's own captions. The same for every row: a close-up caption that was also drawn stays among them."""
    own = v.get("own")
    if own is None:                                         # parts written before 26 December 03:10 keep the order "drawn, then what only a close-up gave"
        own = list(v["lp"])
        for t in dict.fromkeys(reversed([t for t in v["edits"].values() if t])):
            if own and own[-1] == t:
                own.pop()
    return sorted(own, key=lambda t: -v["lp"][t])[:MOST]


def asked(k, v):
    """What the witness is asked to believe: the likeliest own captions and both close-up captions; its own rewrite is added in believe()."""
    return [t for t in dict.fromkeys([*sampled(v), *v["edits"].values()]) if t]


def believe(a):
    from lcr import claims
    norm = lambda t: " ".join(claims.words(t)); W, pic = Witness(), pictures(); V, Q = merged("write"), merged("doubt"); T = sorted({(k.split("|")[0], t) for k, v in V.items() for t in [*asked(k, v), norm(Q[k]["repair"])]}); ids = sorted({i for i, _ in T}); mine = set(part(ids, a)[0]); x = part(ids, a)[1]
    loop([(f"{i}|{t}", i, t) for i, t in T if i in mine], OUT / f"believe{x}.json", lambda B: dict(zip([b[0] for b in B], W.wrong([b[2] for b in B], [pic(b[1]) for b in B]))), 64)


def direct(a):
    W, pic = Witness(), pictures(); D, x = part([(i, i) for i in sorted({i for i, _ in pairs()})], a); loop(D, OUT / f"direct{x}.json", lambda B: dict(zip([b[0] for b in B], W.say([DIRECT] * len(B), [pic(b[1]) for b in B]))), 32)


def rows(name, pick=None):
    """{row: {image: caption}}: draft; chain (the system); no_look (own captions only); elsewhere; plain (the candidates of the chain, but the witness is not asked about them); rewrite (the witness writes itself)"""
    import one_repair as O
    import spelling
    from lcr import claims
    norm = lambda t: " ".join(claims.words(t)); words = spelling.lexicon(); base = load(OUT / "items.json")[name]; Q, V, B = merged("doubt"), merged("write"), merged("believe"); R = {r: dict(base) for r in ("draft", "chain", "no_look", "elsewhere", "plain", "rewrite")}
    for i, t in base.items():
        k = f"{i}|{t}"
        if k not in V:
            if Q[k]["wrong"] > 0:                           # a lost part must not look like a caption that nothing was wrong with
                raise SystemExit(f"{k}: doubted, but its candidates are missing")
            continue
        v = V[k]; e = v["edits"]; own = {q: v["lp"][q] for q in sampled(v)}; fine = lambda q: q != t and not O.C.broken(q, t) and spelling.broken(q, words) is None and len(q.split()) >= O.SHORT; ok = lambda q: fine(q) and B[f"{i}|{q}"] < 0; score = pick(i) if pick else (lambda q, lp: lp); ed = lambda n: {e[n]: v["lp"][e[n]]} if e[n] in v["lp"] else {}
        for r, pool, test in (("chain", own | ed("re_look"), ok), ("no_look", own, ok), ("elsewhere", own | ed("re_else"), ok), ("plain", own | ed("re_look"), fine)):
            c = [q for q in pool if test(q)]; R[r][i] = max(c, key=lambda q: score(q, pool[q])) if c else t
        w = norm(Q[k]["repair"]); R["rewrite"][i] = w if w != t and B[f"{i}|{w}"] < 0 else t
    return R


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("step", choices=("doubt", "write", "believe", "direct")); p.add_argument("--part", default="0/1"); a = p.parse_args()
    from lcr import config
    config.require_frozen(*{i.rsplit("_", 1)[0] for i, _ in pairs()}); OUT.mkdir(parents=True, exist_ok=True); dict(doubt=doubt, write=write, believe=believe, direct=direct)[a.step](a)
