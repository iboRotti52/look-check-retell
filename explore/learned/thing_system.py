"""Check and Retell for things outside the 80 COCO objects (protocol, "Üçüncü göz"). No label is read.

    python explore/learned/thing_system.py --stems cocofit0 ... --low T      # GPU, after eye_system.py, verb_system.py and thingeye.py apply -> explore/combined/out/thing_<stem>.json; resumes
    python explore/learned/thing_system.py --count cocofit0 ... --low T      # CPU: only how many are doubted
Doubt: the least believed thing of the caption, if P(present) < T. Repairs: cut the phrase; go: the captioner writes on from before it with other words; own: its 50 captions. All must pass Check with all three eyes.
Only captions that neither the object nor the action step touched: at most one repair per caption.
"""
import argparse

import numpy as np

import verb_system as V      # first: its folder's signals.py
import thing_exam as X
import thingeye as M
from lcr import cache, chair, claims, coco, config, subtract

Y, HIGH = V.Y, .5


class Things:
    def __init__(self, images, metric):
        z = np.load(M.STORE / f"tag_{images}.npz"); self.names = list(map(str, z["names"])); self.p = {str(i): 1 / (1 + np.exp(-x.astype(np.float64))) for i, x in zip(z["ids"], z["logits"])}; self.lex, self.metric, self.memo = X.lexicon(metric), metric, {}

    def of(self, i, text):
        """{thing: (belief, first word, number of words)}"""
        t = self.memo.setdefault(text, X.things(text, self.metric, self.lex)); return {w: (X.belief(self.p, self.names, i, self.lex[w]), *at) for w, at in t.items()}


def base(stem):
    """Captions after the word step that no later step has touched."""
    C = V.base(stem); D = cache.load_json(Y.OUT / f"verb_{stem}.json"); return {i: t for i, t in C.items() if not (i in D and D[i]["tell"])}


def run(stem, w, metric, B, low, count):
    images = stem.split("-")[0]; dst = Y.OUT / f"thing_{stem}.json"; T, eye, C = Things(images, metric), V.Eye(images), base(stem); Q = {}
    for i, t in C.items():
        q = {k: v for k, v in T.of(i, t).items() if v[0] == v[0]}
        if q and (o := min(q, key=lambda k: q[k][0])) and q[o][0] < low:
            Q[i] = dict(word=o, p=round(q[o][0], 4), at=q[o][1], n=q[o][2])
    print(stem, len(C), "captions,", len(Q), "with a doubted thing", flush=True)
    if count or dst.exists():
        return Q, C
    import torch
    import zoomed as Z
    from claim_features import SAMPLING
    from draws import log_prob
    from offlist_extract import named
    z = np.load(config.CACHE / "learned" / f"tag_{images}.npz"); names = list(map(str, z["names"])); seen = {str(i): dict(zip(names, map(float, v))) for i, v in zip(z["ids"], z["logits"])}; cap, out = w.cap, {}; said = lambda t: frozenset(set(metric.mentions(t)) - {"orange"})
    for n, (i, d) in enumerate(Q.items()):
        text = C[i]; ws = text.split(); at, word = d["at"] + d["n"] - 1, d["word"]; mine = {a["lemma"] for a in V.W.actions(text)}; here = set(T.of(i, text)) - {word}
        def ok(t):
            q = T.of(i, t); return bool(t and t != text and word not in q and word not in t and all(k in here or v[0] >= HIGH for k, v in q.items() if v[0] == v[0]) and all(B(seen[i][o]) >= .5 for o in said(t)) and all((p := eye.true(i, a["lemma"])) is None or p >= V.HIGH or a["lemma"] in mine for a in V.W.actions(t)) and not Y.C.broken(t, text) and Y.spelling.broken(t, w.words) is None)
        with torch.no_grad():
            full = w.image(i)[1]
            with named(ws[at], word):
                cut = subtract.subtract(text, word, lambda t: subtract.fluency(cap, full, t)) or ""; pre = Z.locked(text, word)
            bad = [[*cap.tok(x, add_special_tokens=False)["input_ids"]] for x in {ws[at], metric.singular(ws[at])}]; ids = torch.tensor([[cap.bos, *cap.tok(claims.hyphen(" ".join(pre)), add_special_tokens=False)["input_ids"]]], device=cap.dev); mask = torch.ones(full.shape[:2], dtype=torch.long, device=cap.dev)
            go = [Y.C.words(t) for t in cap.decode(cap.model.text_decoder.generate(input_ids=ids, encoder_hidden_states=full, encoder_attention_mask=mask, num_beams=5, num_return_sequences=5, max_new_tokens=30, min_new_tokens=1, bad_words_ids=bad, eos_token_id=cap.sep, pad_token_id=cap.pad))]
            k = w.R.DRAWS; torch.manual_seed(w.R.seed(i)); enc = full.repeat_interleave(k, 0); own = [Y.C.words(t) for t in cap.decode(cap.model.text_decoder.generate(input_ids=torch.full((k, 1), cap.bos, dtype=torch.long, device=cap.dev), encoder_hidden_states=enc, encoder_attention_mask=torch.ones(enc.shape[:2], dtype=torch.long, device=cap.dev), do_sample=True, max_new_tokens=30, min_new_tokens=5, eos_token_id=cap.sep, pad_token_id=cap.pad, **SAMPLING["n1"]))]
            S = list(dict.fromkeys([text, *([Y.C.words(cut)] if cut else []), *go, *own])); lp = dict(zip(S, map(float, log_prob(cap, full, [claims.hyphen(t) + "." for t in S]))))
        keep = said(text); good = lambda A: max((t for t in dict.fromkeys(A) if ok(t)), key=lambda t: (len(said(t) & keep), lp[t]), default=None); out[i] = dict(d, draft=text, cut=good([Y.C.words(cut)] if cut else []), go=good(go), own=good(own), tried=dict(cut=cut, go=go))
        if n % 20 == 0:
            print(stem, n, "/", len(Q), flush=True)
    cache.save_json(out, dst); print(stem, "done:", {a: sum(v[a] is not None for v in out.values()) for a in ("cut", "go", "own")}, flush=True); return Q, C


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stems", nargs="+"); ap.add_argument("--count", nargs="+"); ap.add_argument("--low", type=float, required=True); a = ap.parse_args(); S = a.stems or a.count; config.require_frozen(*(s.split("-")[0] for s in S)); coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); w = Y.Writer() if a.stems else None
    for s in S:
        Q, C = run(s, w, metric, Y.E.belief(), a.low, not a.stems)
        if a.count:
            [print("  ", Q[i]["p"], Q[i]["word"], "|", C[i]) for i in list(Q)[::max(len(Q) // 14, 1)]]
