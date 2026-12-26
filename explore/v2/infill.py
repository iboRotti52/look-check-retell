"""Version two, part 1: change only the doubted words (protocol, "İKİNCİ SÜRÜM"). The words before and after the doubted span stay as they are; our captioner fills the gap with a close look at Look's place; the witness must believe the whole caption.

    python explore/v2/infill.py --names validation cocodev0 [--part k/n]     GPU, after witness_system.py doubt -> output/witness/v2/infill*.json (resumes)
rows(name): CPU: {infill: gap first, else the chain of version one; only: gap or draft; union: every believed candidate of both, the likeliest}"""
import argparse
import difflib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "explore/zoom", "explore/cem", "scripts", "")]
import witness_system as S  # noqa: E402

OUT = ROOT / "output/witness/v2"; ROUNDS, DRAWS, LONGEST, MOST, CHUNK = 3, 48, 4, 24, 12      # CHUNK: at a time, on every GPU, so that the draws do not depend on its memory; 48 at once did not fit next to the witness on 22 GB


FORCED = 'This caption has at least one wrong detail: "{t}"\nLook at the picture carefully and rewrite the caption, changing as few words as possible so that it becomes correct. Write only the caption.'


def span(ws, new):
    """(a, b): the first stretch of ws that the witness would change; a == b: it would put something in before word a. None: nothing."""
    return next(((a, b) for op, a, b, _, _ in difflib.SequenceMatcher(None, ws, new, autojunk=False).get_opcodes() if op != "equal"), None)


def gaps(ws, a, b, texts):
    """Captions with the gap [a, b) filled by the first 1 to LONGEST words that a continuation of ws[:a] wrote there; without the gap as well."""
    out = [ws[:a] + ws[b:]] if b > a else []
    for t in texts:
        if t[:a] == ws[:a]:
            out += [t[: a + n] + ws[b:] for n in range(1, min(LONGEST, len(t) - a) + 1)]
    return [t for t in dict.fromkeys(" ".join(w) for w in out) if t != " ".join(ws)]


class Filler:
    def __init__(self):
        import torch
        import zoomed as Z
        from claim_features import SAMPLING

        import eye_system as Y
        import one_repair as O
        import spelling
        self.torch, self.Z, self.Y, self.O, self.sp = torch, Z, Y, O, spelling; self.W = Y.Writer(); self.cap = self.W.cap; self.words = spelling.lexicon(); self.kw = SAMPLING["n1"]

    def place(self, im, full, t, at):
        from lcr import claims, look, look_v4
        from lcr.region_evidence import candidates
        cap, W, Z, ws = self.cap, self.W, self.Z, t.split(); ids, mask = cap.encode_captions([claims.hyphen(t) + "."]); attn, _ = cap.cross_attention(full, ids.to(cap.dev)); words, pos = cap.word_alignment(ids[0])
        if words != ws:
            return None
        prop = W.X.det.proposals([im])[0]; m = look.smooth_map(look_v4.attention_map(attn[0], pos[at], int(mask.sum()) - 1, W.X.heads), W.X.sigma); top, _ = candidates(m, prop, "thing", W.rule); return [float(v) for v in prop["boxes"][top[0]]] if len(top) else None

    def __call__(self, i, t, a, b):
        """{caption: log-probability}, Look's box"""
        from draws import log_prob
        from lcr import claims
        torch, Z, cap, ws = self.torch, self.Z, self.cap, t.split()
        with torch.no_grad():
            im, full = self.W.image(i); box = self.place(im, full, t, min(a, len(ws) - 1)); emb = full
            if box:
                emb = torch.cat([full, Z.encode(cap, [Z.crop(im, Z.square(box, im.size, Z.MARGIN))]).float()], 1)
            pre = torch.tensor([[cap.bos, *cap.tok(claims.hyphen(" ".join(ws[:a])), add_special_tokens=False)["input_ids"]]] * CHUNK, device=cap.dev); enc = emb.expand(CHUNK, -1, -1); torch.manual_seed(self.W.R.seed(i)); draws = []
            for _ in range(DRAWS // CHUNK):
                draws += cap.decode(cap.model.text_decoder.generate(input_ids=pre, attention_mask=torch.ones_like(pre), encoder_hidden_states=enc, encoder_attention_mask=torch.ones(enc.shape[:2], dtype=torch.long, device=cap.dev), do_sample=True, max_new_tokens=8, min_new_tokens=1, eos_token_id=cap.sep, pad_token_id=cap.pad, **self.kw))
            T = [q for q in gaps(ws, a, b, [claims.words(x) for x in draws]) if self.sp.broken(q, self.words) is None and not self.O.C.broken(q, t) and len(q.split()) >= self.O.SHORT]; lp = log_prob(cap, full, [claims.hyphen(q) + "." for q in T], bs=16) if T else []
        return dict(sorted(((q, round(float(v), 4)) for q, v in zip(T, lp)), key=lambda x: -x[1])[:MOST]), box


def repair(i, t, first, wrong, fill, ask, correct):
    """Rounds of filling. first: the witness's correction of t; wrong: its doubt; ask(texts) -> doubts; correct(text) -> correction."""
    from lcr import claims
    base, now, R = t, wrong, []
    for r in range(ROUNDS):
        s = span(base.split(), claims.words(first if r == 0 else correct(base)))
        if s is None:
            break
        lp, box = fill(i, base, *s)
        if not lp:
            break
        d = dict(zip(lp, ask(list(lp)))); R.append(dict(base=base, span=s, box=box, lp=lp, wrong=d)); ok = [q for q in lp if d[q] < 0]
        if ok:
            return max(ok, key=lp.get), R
        best = min(d, key=d.get)
        if d[best] >= now:
            break
        base, now = best, d[best]
    return None, R


def run(a):
    from lcr import coco, config
    coco.register(); I = S.load(S.OUT / "items.json"); Q = S.merged("doubt"); config.require_frozen(*{i.rsplit("_", 1)[0] for n in a.names for i in I[n]}); D = sorted({(f"{i}|{t}", i, t) for n in a.names for i, t in I[n].items() if Q[f"{i}|{t}"]["wrong"] > 0}); k, n = map(int, a.part.split("/")); OUT.mkdir(parents=True, exist_ok=True); W, pic, F = S.Witness(), S.pictures(), Filler()

    def one(key, i, t):
        im = pic(i); best, R = repair(i, t, Q[key]["repair"], Q[key]["wrong"], F, lambda T: [x for s in range(0, len(T), CHUNK) for x in W.wrong(T[s : s + CHUNK], [im] * len(T[s : s + CHUNK]))], lambda q: W.say([S.REPAIR.format(t=q)], [im])[0]); return dict(final=best, rounds=R)
    if not a.again:
        return S.loop(D[k::n], OUT / f"infill_{k}.json", lambda B: {key: one(key, i, t) for key, i, t in B}, 2)
    V = parts("infill"); D = [d for d in D if not V[d[0]]["final"]]                 # doubted, but the witness did not say where, or nothing was believed: it is told that something is wrong and asked once more

    def two(key, i, t):
        im = pic(i); q = W.say([FORCED.format(t=t)], [im])[0]; best, R = repair(i, t, q, Q[key]["wrong"], F, lambda T: [x for s in range(0, len(T), CHUNK) for x in W.wrong(T[s : s + CHUNK], [im] * len(T[s : s + CHUNK]))], lambda q: W.say([FORCED.format(t=q)], [im])[0]); return dict(asked=q, final=best, rounds=R)
    S.loop(D[k::n], OUT / f"again_{k}.json", lambda B: {key: two(key, i, t) for key, i, t in B}, 2)


def parts(n):
    return {k: v for f in sorted(OUT.glob(f"{n}_[0-9]*.json")) for k, v in json.loads(f.read_text()).items()}


def rows(name):
    base, V, A, chain = S.load(S.OUT / "items.json")[name], parts("infill"), parts("again"), S.rows(name)["chain"]; Q, P, B = S.merged("doubt"), S.merged("write"), S.merged("believe"); R = {r: dict(base) for r in ("infill", "only", "union")}; R["chain"] = chain
    asked = all(f"{i}|{t}" in A for i, t in base.items() if Q[f"{i}|{t}"]["wrong"] > 0 and not V[f"{i}|{t}"]["final"])      # the second question was only put on some sets
    for i, t in base.items():
        k = f"{i}|{t}"
        if Q[k]["wrong"] <= 0:
            continue
        v = V[k]; f = v["final"]; R["only"][i] = f or t; R["infill"][i] = f or chain[i]; c = {q: x for r in v["rounds"] for q, x in r["lp"].items() if r["wrong"][q] < 0}
        if chain[i] != t:
            c[chain[i]] = P[k]["lp"][chain[i]]
        R["union"][i] = max(c, key=c.get) if c else t
        if asked:
            g = f or A[k]["final"]; R.setdefault("infill+", dict(base))[i] = g or chain[i]; R.setdefault("only+", dict(base))[i] = g or t
    return R


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--names", nargs="+", required=True); p.add_argument("--part", default="0/1"); p.add_argument("--again", action="store_true"); run(p.parse_args())
