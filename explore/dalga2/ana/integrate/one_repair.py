"""Retell: one doubt, one repair (protocol, "Tek şüphe, tek onarım").

    Check does not believe a word (it is none) or an object of the draft
    -> the captioner tells the picture again: its 50 own captions, and its caption continued from the draft with a close look at the place that Look found for the doubted word
    -> of the captions in which Check believes every object and every verb and in which every word is a word, Retell takes the one that people would most likely say of this picture; if there is none, the draft stays
    (A draft with nothing but a doubted action is left to verb_system.py: there Check knows the better verb, so the captioner says it and goes on. The blind judge preferred that, 17 to 6.)

    score(caption) = log(fit + .05) + log-probability of the captioner
    fit            = sum over its content words of idf^2 * (share of people who would write the word, by the word eye) / length of its idf vector: the expected overlap with a human caption

    python explore/learned/one_repair.py --stems coco0 ...      # GPU, after eye_system.py and verb_system.py: own captions for drafts doubted for a word only -> explore/combined/out/own_<stem>.json; resumes by stem
rows(stem): CPU, no label. say_idf.json was made once from cocofit pictures, without labels.
"""
import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(ROOT / "explore/roots/eylem_sayi")]
import eye_system as Y  # noqa: E402
import spelling  # noqa: E402
import verb_system as VS  # noqa: E402
import wordeye as M  # noqa: E402
import words as W  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

C, SHORT, FLOOR = Y.C, 5, .05


def fit(text, use, idf):
    """use: {word: share of people who write it}; a word that the eye was not taught counts as never used."""
    ws = [w for w in dict.fromkeys(re.findall(r"[a-z]+", text)) if w not in M.FUNCTION]; top = max(idf.values()); a = [idf.get(w, top) for w in ws]
    return sum(x * x * use.get(w, 0.) for x, w in zip(a, ws)) / math.sqrt(sum(x * x for x in a)) if ws else 0.


def choose(pool, ok, use, idf):
    """pool: {caption: log-probability}. The best believed caption or None; use=None: the most probable one."""
    T = [t for t in pool if ok(t)]; return max(T, key=lambda t: (math.log(fit(t, use, idf) + FLOOR) if use is not None else 0) + pool[t]) if T else None


def doubts(stem):
    """({image: kinds of doubt}, the object part of Check)"""
    D = cache.load_json(Y.OUT / f"sys_{stem}.json"); K = {}
    for kind, q in (("word", D["spelt"]), ("object", D["doubted"])):
        for i in q:
            K.setdefault(i, []).append(kind)
    return K, D["doubted"]


class Belief:
    """What Check believes of the pictures of one split."""
    def __init__(self, images):
        z = np.load(config.CACHE / f"learned/tag_{images}.npz"); n = list(map(str, z["names"])); self.seen = {str(i): dict(zip(n, map(float, v))) for i, v in zip(z["ids"], z["logits"])}; self.eye, self.B, self.metric, self.words = VS.Eye(images), Y.E.belief(), chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), spelling.lexicon()

    def use(self, i):
        return {n: float(self.eye.p[i][k]) for n, k in self.eye.at.items() if n[0] != "?"}

    def ok(self, i, draft, objects=True):
        """objects=False: the control that never asks about objects"""
        home = C.words(draft); return lambda t: bool(t) and t != home and not C.broken(t, home) and spelling.broken(t, self.words) is None and len(t.split()) >= SHORT and (not objects or all(self.B(self.seen[i][o]) >= .5 for o in set(self.metric.mentions(t)) - {"orange"})) and all((p := self.eye.true(i, a["lemma"])) is None or p >= VS.LOW for a in W.actions(t))


def rows(stem):
    """system; its controls no_look (own captions only), elsewhere (another place instead of Look's), pool (the most probable believed own caption: plain re-ranking), no_object (objects are neither doubted nor asked about)"""
    raw = {r["id"]: r["draft"] for r in cache.load_json(Y.P / f"A_{stem}_lcr4.json")}; K, D = doubts(stem); own = cache.load_json(Y.OUT / f"own_{stem}.json"); idf, E = cache.load_json(HERE / "say_idf.json"), Belief(stem.split("-")[0]); out = {a: dict(raw) for a in ("system", "no_look", "elsewhere", "pool", "no_object")}
    for i, kinds in K.items():
        v = D.get(i); pool = v["pool"] if v else own[i]; use, ok = E.use(i), E.ok(i, raw[i]); edit = lambda k: {v["edits"][k]: v["lp"][v["edits"][k]]} if v and v["edits"][k] else {}
        new = dict(system=choose(pool | edit("re_look"), ok, use, idf), no_look=choose(pool, ok, use, idf), elsewhere=choose(pool | edit("re_else"), ok, use, idf), pool=choose(pool, ok, None, idf), no_object=choose(pool, E.ok(i, raw[i], False), use, idf) if set(kinds) - {"object"} else None)
        for a, t in new.items():
            out[a][i] = t or raw[i]
    return out


def objects(stem):
    """{image: caption} for drafts with a doubted object: the repair that the gain rule (eye_law.py) is about; a draft without a believed repair stays, with its words made real."""
    raw = {r["id"]: r["draft"] for r in cache.load_json(Y.P / f"A_{stem}_lcr4.json")}; S = cache.load_json(Y.OUT / f"sys_{stem}.json"); idf, E = cache.load_json(HERE / "say_idf.json"), Belief(stem.split("-")[0]); return {i: choose(v["pool"] | ({t: v["lp"][t]} if (t := v["edits"]["re_look"]) else {}), E.ok(i, raw[i]), E.use(i), idf) or C.words(S["spelt"].get(i, raw[i])) for i, v in S["doubted"].items()}


def draw(stems):
    import torch

    from claim_features import SAMPLING
    from draws import log_prob
    W_ = Y.Writer(); cap, n = W_.cap, W_.R.DRAWS
    for s in stems:
        dst = Y.OUT / f"own_{s}.json"
        if dst.exists():
            continue
        images = s.split("-")[0]; draft = {r["id"]: r["draft"] for r in cache.load_json(Y.P / f"A_{images}_lcr4.json")}; K, D = doubts(s); out = {}
        for i in sorted(set(K) - set(D)):
            with torch.no_grad():
                full = W_.image(i)[1]; torch.manual_seed(W_.R.seed(i)); enc = full.repeat_interleave(n, 0)
                seq = cap.model.text_decoder.generate(input_ids=torch.full((n, 1), cap.bos, dtype=torch.long, device=cap.dev), encoder_hidden_states=enc, encoder_attention_mask=torch.ones(enc.shape[:2], dtype=torch.long, device=cap.dev), do_sample=True, max_new_tokens=30, min_new_tokens=5, eos_token_id=cap.sep, pad_token_id=cap.pad, **SAMPLING["n1"])
                T = list(dict.fromkeys([draft[i], *cap.decode(seq)])); out[i] = {C.words(t): round(float(v), 4) for t, v in zip(T, log_prob(cap, full, T))}
        cache.save_json(out, dst.with_suffix(".part")); dst.with_suffix(".part").rename(dst); print(s, len(out), "pictures", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stems", nargs="+", required=True); a = ap.parse_args(); config.require_frozen(*(s.split("-")[0] for s in a.stems)); coco.register(); draw(a.stems)
