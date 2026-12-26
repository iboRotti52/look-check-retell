"""Check and Retell for actions (protocol, "Eylem düzeltmesi"): a verb is doubted by the word eye, its rival is named, the caption is repaired. No label is read.

    python explore/learned/verb_system.py --stems cocofit0 cocofit1 ...      # GPU, after rivaleye.py apply and eye_system.py -> explore/combined/out/verb_<stem>.json; resumes
    python explore/learned/verb_system.py --count cocofit0 ...               # CPU: only how many are doubted
Doubt   ?verb = share of the people who write this verb or a kin among those who write it or an excluding verb. Doubted if below LOW while a rival is above HIGH and is a word that people use here (USE); only for a living subject.
Retell  swap: the rival in the same form, nothing else changes; tell: the captioner writes on after the rival; own: its own 50 captions. All must pass Check: every object and every judged verb believed, real words only.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "roots/eylem_sayi"), str(HERE)]
import verbs as V  # noqa: E402      # before eye_system: another folder on its path also has a signals.py
import words as W  # noqa: E402

import eye_system as Y  # noqa: E402
from lcr import cache, chair, claims, coco, config  # noqa: E402

LOW, HIGH, USE = .2, .5, .1
LIVING = {"person", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
ING = dict(sit="sitting", lay="laying", ride="riding", run="running", swim="swimming", drive="driving", skate="skating", slide="sliding", smoke="smoking", cut="cutting", hit="hitting", swing="swinging", pet="petting", type="typing", write="writing", shop="shopping", graze="grazing", skateboard="skateboarding", ski="skiing")
S_ = dict(fly="flies", carry="carries", catch="catches", brush="brushes", push="pushes", perch="perches", crouch="crouches")


def inflect(verb, like):
    """The rival in the form of the doubted word: standing -> walking, stands -> walks, stand -> walk."""
    return ING.get(verb, verb + "ing") if like.endswith("ing") else S_.get(verb, verb + "s") if like.endswith("s") else verb if W.lemma(like) == like else None


class Eye:
    def __init__(self, images, folder="rival"):
        z = np.load(config.CACHE / f"learned/{folder}/tag_{images}.npz"); self.names = list(map(str, z["names"])); self.at = {n: k for k, n in enumerate(self.names)}; self.p = {str(i): 1 / (1 + np.exp(-x)) for i, x in zip(z["ids"], z["logits"].astype(np.float64))}; self.forms = {}
        for w, n in self.at.items():
            if w[0] != "?" and (v := W.lemma(w)):
                self.forms.setdefault(v, []).append(n)

    def true(self, i, v):
        """Belief in the verb against its rivals, None if the eye was not taught it."""
        k = self.at.get(f"?{v}"); return None if k is None else float(self.p[i][k])

    def used(self, i, v):
        n = self.forms.get(v, []); return float(1 - np.prod(1 - self.p[i][n])) if n else 0.


def is_noun(ws, tags, k, lemma, metric):
    """A verb form that names a thing: "swim trunks", "a swimming pool", "a water slide"."""
    if tags[k].startswith("VB"):
        return False
    before = ws[k - 1] if k else ""; return k + 1 < len(ws) and tags[k + 1].startswith("NN") or ws[k] == lemma and before not in {"and", "to"} and metric.node.get(metric.singular(before)) not in LIVING


def doubt(eye, i, text, metric):
    """The least believed action of a living subject and its rivals, most believed first; or None."""
    import nltk
    ws = W.toks(text); tags = [t for _, t in nltk.pos_tag(ws)]; live = [k for k, w in enumerate(ws) if metric.node.get(metric.singular(w)) in LIVING]; best, told = None, {a["lemma"] for a in W.actions(text)}      # a rival that the caption already states of somebody is explained
    for a in W.actions(text):
        p = eye.true(i, a["lemma"])
        if p is None or p >= LOW or not any(k < a["at"] for k in live) or a["lemma"] == "park" or is_noun(ws, tags, a["at"], a["lemma"], metric):
            continue
        r = sorted(((eye.true(i, u), u) for u in V.rivals(a["lemma"]) if f"?{u}" in eye.at and u != "park" and u not in told and eye.true(i, u) >= HIGH and eye.used(i, u) >= USE), reverse=True)
        if r and (best is None or p < best["p"]):
            best = dict(a, p=p, rivals=[(u, round(q, 3)) for q, u in r[:3]])
    return best


def base(stem):
    """Captions that the word step may have changed and the object step did not: at most one of the two repairs per caption."""
    D = cache.load_json(Y.OUT / f"sys_{stem}.json"); c = Y.captions(stem)["words"]; return {i: Y.C.words(t) for i, t in c.items() if i not in D["doubted"]}


def run(stem, w, metric, B, count, folder="rival", out_dir=None):
    import torch
    images = stem.split("-")[0]; dst = (out_dir or Y.OUT) / f"verb_{stem}.json"; eye = Eye(images, folder); C = base(stem); Q = {i: d for i, t in C.items() if (d := doubt(eye, i, t, metric))}; print(stem, len(C), "captions,", len(Q), "with a doubted action", flush=True)
    if count or dst.exists():
        return Q, C
    import zoomed as Z
    from claim_features import SAMPLING
    from draws import log_prob
    z = np.load(config.CACHE / "learned" / f"tag_{images}.npz"); names = list(map(str, z["names"])); seen = {str(i): dict(zip(names, map(float, v))) for i, v in zip(z["ids"], z["logits"])}; cap, out = w.cap, {}; said = lambda t: frozenset(set(metric.mentions(t)) - {"orange"})
    for n, (i, d) in enumerate(Q.items()):
        text, ws = C[i], C[i].split(); toks = W.toks(text); assert toks == ws, text
        sure = lambda t: all((p := eye.true(i, a["lemma"])) is None or p >= HIGH or a["lemma"] in others for a in W.actions(t)); others = {a["lemma"] for a in W.actions(text)} - {d["lemma"]}      # other verbs of the draft were not doubted
        ok = lambda t: t != text and d["lemma"] not in {a["lemma"] for a in W.actions(t)} and W.actions(t) and all(B(seen[i][o]) >= .5 for o in said(t)) and sure(t) and not Y.C.broken(t, text) and Y.spelling.broken(t, w.words) is None
        with torch.no_grad():
            full = w.image(i)[1]; new = [f for u, _ in d["rivals"] if (f := inflect(u, d["word"]))]; swap = [" ".join([*ws[:d["at"]], f, *ws[d["at"] + 1:]]) for f in new]
            tell = [Y.C.words(Z.finish(cap, full, [[cap.bos, *cap.tok(claims.hyphen(" ".join([*ws[:d["at"]], f])), add_special_tokens=False)["input_ids"]]])[0]) for f in new]
            k = w.R.DRAWS; torch.manual_seed(w.R.seed(i)); enc = full.repeat_interleave(k, 0); own = [Y.C.words(t) for t in cap.decode(cap.model.text_decoder.generate(input_ids=torch.full((k, 1), cap.bos, dtype=torch.long, device=cap.dev), encoder_hidden_states=enc, encoder_attention_mask=torch.ones(enc.shape[:2], dtype=torch.long, device=cap.dev), do_sample=True, max_new_tokens=30, min_new_tokens=5, eos_token_id=cap.sep, pad_token_id=cap.pad, **SAMPLING["n1"]))]
            T = list(dict.fromkeys([text, *swap, *tell, *own])); lp = dict(zip(T, map(float, log_prob(cap, full, [claims.hyphen(t) + "." for t in T]))))
        keep = said(text); good = lambda X: max((t for t in dict.fromkeys(X) if ok(t)), key=lambda t: (len(said(t) & keep), lp[t]), default=None); out[i] = dict(d, draft=text, lp={t: round(lp[t], 3) for t in dict.fromkeys([text, *swap, *tell])}, swap=good(swap), tell=good(tell), own=good(own), swaps=swap, tells=tell)
        if n % 20 == 0:
            print(stem, n, "/", len(Q), flush=True)
    cache.save_json(out, dst); print(stem, "done:", {a: sum(v[a] is not None for v in out.values()) for a in ("swap", "tell", "own")}, flush=True); return Q, C


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stems", nargs="+"); ap.add_argument("--count", nargs="+"); a = ap.parse_args(); S = a.stems or a.count; config.require_frozen(*(s.split("-")[0] for s in S)); coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); w = Y.Writer() if a.stems else None
    for s in S:
        Q, C = run(s, w, metric, Y.E.belief(), not a.stems)
        if a.count:
            for i in list(Q)[::max(len(Q) // 12, 1)]:
                print("  ", round(Q[i]["p"], 2), Q[i]["word"], "->", [(inflect(u, Q[i]["word"]), p) for u, p in Q[i]["rivals"]], "|", C[i])
