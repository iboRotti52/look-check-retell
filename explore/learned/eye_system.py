"""Look-Check-Retell as it stands (protocol, "Sistem 2"): one script from stored drafts to repaired captions. No label is read. GPU, after tagger.py apply on the images.

    python explore/learned/eye_system.py --stems cocodev0 cocodev0-git ...      # drafts A_<stem>_lcr4.json, eye tag_<images>.npz -> explore/combined/out/sys_<stem>.json; resumes

Words   a caption that contains a word that is none ("giraf") is continued from there with real words only.
Check   every COCO object that the caption names gets P(in the image) from the eye; the least believed one is doubted if P < 0.5 (at most one per image).
Look    the captioner's own attention while it wrote that word picks a detector proposal.
Retell  candidates: the captioner writes on from before the phrase with the full image and Look's place enlarged; the phrase is cut; its own 50 captions.
Check   again, on every candidate, in the order rewrite, cut, own captions: the first one whose objects are all believed is taken; without any, the first edit that drops the word. Real words only.
Rows    system; onepool: all candidates at once, the one that keeps most of the believed objects of the draft, then the most probable one; words: only the first step; raw: without it; elsewhere: another place enlarged; no_look: without the rewrite; pool: only own captions; cut; rand: the system on as many random believed words.
"""
import argparse
import zlib

import numpy as np
import torch

import seeing_edits as E
import spelling
from lcr import cache, chair, claims, coco, config, data

C, OUT, P = E.C, E.OUT, config.CACHE / "pipeline"


def judged(draft, seen, metric, B):
    """[(object, P)] of the COCO objects in a draft; "orange" is a colour more often than a fruit."""
    return [(o, B(seen[o])) for o in sorted(set(metric.mentions(draft)) - {"orange"})]


def pick(drafts, seen, metric, B, rng):
    """{image: (object, P)} doubted, and as many random believed words in other images."""
    J = {i: judged(t, seen[i], metric, B) for i, t in drafts.items()}; doubted = {i: min(q, key=lambda x: x[1]) for i, q in J.items() if q and min(p for _, p in q) < .5}
    rest = sorted((i, o, p) for i, q in J.items() if i not in doubted for o, p in q); twin = {}
    for k in rng.permutation(len(rest)):
        i, o, p = rest[k]
        if len(twin) < len(doubted):
            twin.setdefault(i, (o, p))
    return J, doubted, twin


def first(draft, word, pool, edits, B, said, real):
    """The system: the first candidate whose objects are all believed, smallest change first. edits: Look's rewrite, then the cut."""
    e = dict(re_look=edits[0] if real(edits[0]) else "", cut=edits[1] if real(edits[1]) else ""); return E.repair(draft, dict(obj=word, cls=None), e, {t: v for t, v in pool.items() if real(t)}, B, said, True)


def choose(draft, word, pool, edits, B, said, real):
    """pool: {caption: log-probability} of all candidates; edits: the ones to fall back on, in order. real(caption): all its words are words."""
    home = C.words(draft); fits = lambda t: t and t != home and word not in said(t) and not C.broken(t, home) and real(t); keep = {o for o in said(home) if o != word and B(o) >= .5}
    ok = [t for t in pool if fits(t) and all(B(o) >= .5 for o in said(t))]; return max(ok, key=lambda t: (len(said(t) & keep), pool[t])) if ok else next((t for t in edits if fits(t)), home)


class Writer:
    def __init__(self):
        import retell
        self.T = retell.Teller(); self.X, self.cap, self.R = self.T.X, self.T.cap, retell; self.rule = self.X.checker.bundle["look"]; self.words = spelling.lexicon(); self.speller = spelling.Speller(self.cap, self.words)

    @torch.no_grad()
    def image(self, i):
        from zoom import encode
        im = data.load_image(i); return im, encode(self.cap, [im]).float()

    @torch.no_grad()
    def spell(self, i, draft):
        return draft if spelling.broken(draft, self.words) is None else self.speller.repair(self.image(i)[1], draft)

    @torch.no_grad()
    def candidates(self, i, draft, word, own, metric):
        """({re_look, re_else, cut}, {own caption: log-probability}, {edit: log-probability}, Look's box)"""
        import zoomed as Z
        from claim_features import SAMPLING
        from draws import log_prob
        from offlist_extract import named, positions
        from lcr import look, look_v4, subtract
        from lcr.region_evidence import candidates
        cap = self.cap; im, full = self.image(i); ws = claims.words(draft); at = positions(metric, ws).get(word); e = dict(re_look="", re_else="", cut=""); box = None
        if at is not None:
            fluent = lambda t: subtract.fluency(cap, full, t); ids, mask = cap.encode_captions([draft]); attn, _ = cap.cross_attention(full, ids.to(cap.dev)); words, pos = cap.word_alignment(ids[0])
            with named(ws[at], word):
                e["cut"] = subtract.subtract(draft, word, fluent) or ""; prefix = Z.locked(draft, word)
                if words == ws:
                    prop = self.X.det.proposals([im])[0]; m = look.smooth_map(look_v4.attention_map(attn[0], pos[at], int(mask.sum()) - 1, self.X.heads), self.X.sigma); top, _ = candidates(m, prop, "thing", self.rule)
                    if len(top):
                        box = [float(v) for v in prop["boxes"][top[0]]]; view = Z.boxes(dict(id=i, claims=[]), dict(cls=word, rec_att=dict(regions=[dict(box=box)])), im.size, Z.MARGIN)[0]; pre = [cap.bos, *cap.tok(claims.hyphen(" ".join(prefix)), add_special_tokens=False)["input_ids"]]
                        for key, v in (("re_look", "look"), ("re_else", "ctrl")):
                            if v in view:
                                e[key] = Z.finish(cap, torch.cat([full, Z.encode(cap, [Z.crop(im, Z.square(view[v], im.size, Z.MARGIN))]).float()], 1), [pre])[0]
        n = self.R.DRAWS; torch.manual_seed(self.R.seed(i)); enc = full.repeat_interleave(n, 0)
        seq = cap.model.text_decoder.generate(input_ids=torch.full((n, 1), cap.bos, dtype=torch.long, device=cap.dev), encoder_hidden_states=enc, encoder_attention_mask=torch.ones(enc.shape[:2], dtype=torch.long, device=cap.dev), do_sample=True, max_new_tokens=30, min_new_tokens=5, eos_token_id=cap.sep, pad_token_id=cap.pad, **SAMPLING["n1"])
        texts = list(dict.fromkeys([own, *cap.decode(seq)])); score = lambda T: {C.words(t): round(float(v), 4) for t, v in zip(T, log_prob(cap, full, T))} if T else {}
        e = {k: C.words(v) for k, v in e.items()}; edits = [t for t in dict.fromkeys(e.values()) if t]; lp = log_prob(cap, full, [claims.hyphen(t) + "." for t in edits]) if edits else []
        return e, score(texts), {t: round(float(v), 4) for t, v in zip(edits, lp)}, box


def run(stem, W, metric, B, rand=True, bs_log=50):
    images = stem.split("-")[0]; dst = OUT / f"sys_{stem}.json"
    if dst.exists():
        return
    z = np.load(config.CACHE / "learned" / f"tag_{images}.npz"); names = list(map(str, z["names"])); seen = {str(i): dict(zip(names, map(float, v))) for i, v in zip(z["ids"], z["logits"])}; own = {r["id"]: r["draft"] for r in cache.load_json(P / f"A_{images}_lcr4.json")}; memo, real_ = {}, {}; said = lambda t: memo.setdefault(t, frozenset(set(metric.mentions(t)) - {"orange"})); real = lambda t: real_.setdefault(t, spelling.broken(t, W.words) is None)
    raw = {r["id"]: r["draft"] for r in sorted(cache.load_json(P / f"A_{stem}_lcr4.json"), key=lambda r: r["id"])}; draft = {i: W.spell(i, t) for i, t in raw.items()}; spelt = {i: draft[i] for i in raw if draft[i] != raw[i]}; print(stem, len(spelt), "captions with a broken word", flush=True)
    J, doubted, twin = pick(draft, seen, metric, B, np.random.default_rng(zlib.crc32(stem.encode()))); as_was = pick(raw, seen, metric, B, np.random.default_rng(0))[1]; res = dict(judged=J, spelt=spelt, doubted={}, rand={}, raw={})
    jobs = [("doubted", i, q, draft[i]) for i, q in doubted.items()] + [("rand", i, q, draft[i]) for i, q in twin.items() if rand] + [("raw", i, q, raw[i]) for i, q in as_was.items() if i in spelt]      # raw: broken captions as they were, for the row without the first step
    for n, (kind, i, (o, p), text) in enumerate(jobs):
        e, pool, lp, box = W.candidates(i, text, o, own[i], metric); believe = lambda x, i=i, o=o, k=kind: 0. if k == "rand" and x == o else B(seen[i][x])
        go = lambda look, cut: first(text, o, pool, (look, cut), believe, said, real); t = dict(system=go(e["re_look"], e["cut"]))
        if kind == "doubted":
            t |= dict(onepool=choose(text, o, pool | {e[k]: lp[e[k]] for k in ("re_look", "cut") if e[k]}, (e["re_look"], e["cut"]), believe, said, real), elsewhere=go(e["re_else"], e["cut"]), no_look=go("", e["cut"]), pool=go("", ""), cut=E.repair(text, dict(obj=o, cls=None), dict(cut=e["cut"]), {}, believe, said, False))
        res[kind][i] = dict(word=o, p=p, box=box, edits=e, lp=lp, pool=pool if kind == "doubted" else None, text=t)
        if n % bs_log == 0:
            print(stem, n, "/", len(jobs), flush=True)
    cache.save_json(res, dst.with_suffix(".part")); dst.with_suffix(".part").rename(dst); print(stem, len(raw), "drafts,", len(doubted), "doubted, without a place from Look", sum(v["box"] is None for v in res["doubted"].values()), "changed", sum(v["text"]["system"] != C.words(draft[i]) for i, v in res["doubted"].items()), flush=True)


def captions(stem):
    """{row: {image: caption}} of one stem, unedited drafts letter for letter."""
    D = cache.load_json(OUT / f"sys_{stem}.json"); raw = {r["id"]: r["draft"] for r in cache.load_json(P / f"A_{stem}_lcr4.json")}; spelt = raw | {i: C.words(t) for i, t in D["spelt"].items()}; edit = lambda base, d, a: base | {i: v["text"][a] for i, v in d.items() if v["text"][a] != C.words(base[i])}
    out = {a: edit(spelt, D["doubted"], a) for a in ("system", "onepool", "elsewhere", "no_look", "pool", "cut")}; same = {i: v for i, v in D["doubted"].items() if i not in D["spelt"]}; return out | dict(words=spelt, raw=edit(raw, same | D["raw"], "system"), rand=edit(spelt, D["rand"], "system"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stems", nargs="+", required=True); ap.add_argument("--no-rand", action="store_true", help="without the random twin: for the constants of the gain rule"); a = ap.parse_args(); config.require_frozen(*(s.split("-")[0] for s in a.stems)); coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); W, B = Writer(), E.belief()
    for s in a.stems:
        run(s, W, metric, B, not a.no_rand)
