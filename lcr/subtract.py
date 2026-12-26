"""LCR-S, subtract-only Retell: take a distrusted object phrase out of the draft; never write a new word.

Banning a word and regenerating (LCR-G) leaves the slot open and the captioner fills it with another wrong object.
Here only a whole phrase around the word may go, and the frozen captioner picks the most natural remaining sentence.
Cutting arbitrary spans would glue unrelated phrases into new false statements ("a boy in a blue [jacket is holding a
soccer] ball"), so a cut starts where a phrase starts and ends right after the claimed noun.
Definition and gates: docs/RETELL_S4_PROTOKOL.md, "LCR-S".
"""
from __future__ import annotations

import nltk
import numpy as np
import torch

from . import claims, guided, trust
from .region_evidence import GROUP

DELTA, MIN_WORDS, MIN_KEPT, MAX_DROP = 0.25, 3, 0.5, 0.5
DET = set("a an the his her its their some another one two three four five several many".split())
PREP = set("in on at with to by from for near over under into onto through across along around behind between beside "
           "against toward towards down up off past inside outside above below without during like next".split())
PLACE = set("front top side middle edge back".split())                    # 'in front of', 'on the edge of'
CARRY = set("wearing holding carrying riding playing throwing catching eating reading smoking pushing pulling using "
            "chasing hitting kicking climbing driving".split())
BE = set("is are was were".split())
DANGLING = PREP | CARRY | BE | set("a an the and or of while his her their its who that which".split())
PUT = set("put puts putting place places placing".split())                  # 'putting a ball [in a basket]' needs its place
OWNER = set("its his her their".split())
GATES = ("S-s4", "S-arb", "S-s4bel", "S-bel", "S-share")


def phrase(ws: list[str], tags: list[str], at: int) -> tuple[int, int] | None:
    """[start, end) of the noun phrase whose head is ws[at]; None if it cannot be delimited safely."""
    if at + 1 < len(ws) and tags[at + 1] in ("NN", "NNS"):
        return None                                                       # 'tennis [racket] cover'
    s = at
    while s and ws[s - 1] not in PREP | BE | CARRY | {"and", "while", "of"} and (
            ws[s - 1] in DET or tags[s - 1][:2] in ("JJ", "NN", "CD") or tags[s - 1] == "VBN"):
        s -= 1
        if ws[s] in DET:
            break
    if s and ws[s - 1] == "and" and ws[s] not in DET and tags[s - 2][:2] in ("JJ", "NN"):
        if tags[s - 2][:2] != "JJ" or s == at:                            # 'a hat and [scarf]' is a list, fine below
            return (s, at + 1) if s == at and tags[s - 2][:2] == "NN" else None
        return None                                                       # 'a red and white shirt'
    e = at + 1
    tail = ws[e:e + 4]                                                    # belongs to the noun: 'in its mouth', 'on it'
    if tail[:1] == ["in"] and tail[1:2] and tail[1] in OWNER:
        body = 3 if tail[2:3] and tail[2] in ("right", "left") else 2
        if tail[body:body + 1] and tail[body] in ("mouth", "hand", "hands", "arms"):
            e += body + 1
    elif tail[:2] in (["on", "it"], ["on", "them"], ["in", "it"]):
        e += 2
    return s, e


def candidates(text: str, cls: str) -> dict[str, int]:
    """{shortened caption: words removed}; empty if no whole phrase can leave the sentence."""
    ws = claims.words(text)
    tags = [t for _, t in nltk.pos_tag(ws)]
    hits = [i for i, w in enumerate(ws) if claims.word_class(w) == cls]
    found = {c.cls for c in claims.extract_from_words(ws)}
    span = phrase(ws, tags, hits[0]) if len(hits) == 1 and cls in found else None
    if span is None or span[0] == 0:                                      # absent, repeated, unsafe, or the subject
        return {}
    s, e = span
    starts = set()
    if ws[s - 1] == "and":
        starts.add(s - 1)                                                 # 'a shirt [and a hat]'
    else:
        k = s
        if ws[k - 1] == "of":
            place = k - 2 >= 0 and ws[k - 2] in PLACE
            if not place:
                return {}                                                 # 'a group of [people]'
            k -= 2
            k -= ws[k - 1] in DET
        while k and ws[k - 1] in PREP:
            k -= 1
        if k < s:
            starts.add(k)
        if k and ws[k - 1] in CARRY:
            starts.add(k - 1)                                             # '[wearing a hat]'
    out = {}
    for b in starts:
        left, right = ws[:b], ws[e:]
        if right and right[0] in ("of", "that", "which", "who", "s"):
            continue                                                      # its complement would be left hanging
        if ws[b] in PREP and PUT & set(left):
            continue
        if right and right[0] == "and" and ws[b] != "and" and len(right) > 1 and right[1] not in CARRY | BE:
            left, right = left + ws[b:s], right[1:]                       # 'in [a hat and] scarf'
        elif right and right[0] == "and" and left and left[-1] in BE:
            right = right[1:]                                             # 'is [wearing a hat and] smiling'
        if left and left[-1] in BE and right[:1] == ["while"]:
            continue                                                      # 'a man [is holding a ball] while another man watches'
        if left and left[-1] in BE and (not right or right[0] in {"and"} | PREP):
            left = left[:-1]                                              # 'a man is [on a bike] in the park'
        if left and left[-1] == "and":
            left = left[:-1]
        new = left + right
        if (not left or len(new) < max(MIN_WORDS, MIN_KEPT * len(ws)) or new[-1] in DANGLING
                or not {c.cls for c in claims.extract_from_words(new)} <= found - {cls}):
            continue
        out[" ".join(new)] = len(ws) - len(new)
    return out


@torch.no_grad()
def fluency(cap, emb: torch.Tensor, texts: list[str], bs: int = 64) -> np.ndarray:
    """Mean log-probability per token of each caption on the image, end token included. emb: (577, 768)."""
    out = []
    for s in range(0, len(texts), bs):
        ids, mask = cap.encode_captions([claims.hyphen(t) + " ." for t in texts[s:s + bs]])
        ids, mask = ids.to(cap.dev), mask.to(cap.dev)
        lp = torch.log_softmax(cap.decoder_forward(ids, mask, emb.expand(len(ids), -1, -1)).logits.float(), -1)
        got = lp[:, :-1].gather(2, ids[:, 1:, None])[..., 0] * mask[:, 1:]
        out += (got.sum(1) / mask[:, 1:].sum(1)).tolist()
    return np.array(out)


def subtract(text: str, cls: str, score) -> str:
    """score(list of captions) -> array. The draft comes back unchanged when no deletion is possible."""
    cand = candidates(text, cls)
    if not cand:
        return text
    texts = list(cand)
    lp = score([*texts, " ".join(claims.words(text))])
    lp, draft = lp[:-1], lp[-1]
    if lp.max() < draft - MAX_DROP:
        return text                                                       # every cut reads much worse than the draft
    own = {c.cls for c in claims.extract(text)} - {cls}
    near = [j for j in range(len(texts)) if lp[j] >= lp.max() - DELTA]
    j = min(near, key=lambda j: (len(own - {c.cls for c in claims.extract(texts[j])}), cand[texts[j]], -lp[j]))
    return texts[j]


def belief_features(claim: dict, sig: dict, share: dict) -> list[float] | None:
    """[detector margin, share of sampled captions that name the class]; None where trust.features has no answer."""
    f = trust.features(claim, sig)
    return None if f is None else [f[0], share.get(claim["cls"], 0.0)]


def eligible(claim: dict, sig: dict) -> bool:
    return claim["kind"] == "thing" and trust.features(claim, sig) is not None


def flagged(row: dict, sig: dict, share: dict, models: dict, gate: str) -> list[dict]:
    """Claims the gate distrusts. models: {'arbiter', 'belief', 'share'} -> fitted lcr.trust models."""
    out = []
    for c in row["claims"]:
        if not eligible(c, sig):
            continue
        s4 = c["rec_att"]["action"] in ("replace", "remove")
        f = belief_features(c, sig, share)
        ok = {"S-s4": lambda: s4,
              "S-arb": lambda: s4 and trust.p_supported(models["arbiter"], trust.features(c, sig)) < 0.5,
              "S-s4bel": lambda: s4 and trust.p_supported(models["belief"], f) < 0.5,
              "S-bel": lambda: trust.p_supported(models["belief"], f) < 0.5,
              "S-share": lambda: trust.p_supported(models["share"], f[1:]) < 0.5}[gate]()
        if ok:
            out.append(c)
    return out


def rename(text: str, claim: dict) -> str:
    """S4's substitute written over the claimed word (the +rep variant)."""
    ws = claims.words(text)
    at = next((c.index for c in claims.extract_from_words(ws) if c.cls == claim["cls"]), None)
    if at is None:
        return text
    new = guided.substitute_word(claim["word"], claim["rec_att"]["substitute"])
    return " ".join([*guided.article(ws[:at], new), new, *ws[at + 1:]])


def edit(row: dict, bad: list[dict], score, replace: bool = False) -> str:
    text = row["draft"]
    for c in bad:
        new = rename(text, c) if replace and c["rec_att"]["action"] == "replace" else subtract(text, c["cls"], score)
        text = new
    return text


def random_twin(rows: list[dict], sigs: dict, bad: dict[str, list[dict]], changed: set[str], rng: np.random.Generator,
                scorer) -> dict[str, str]:
    """Matched control: for every caption the gate changed, the same operator on one random eligible claim of the same
    vocabulary group (clothing for clothing, animal for animal), one per image. Flagged claims stay in the pool: leaving
    them out made the control worse than chance (explore/redteam/REVIEW.md, F3)."""
    pool = {}
    for j in rng.permutation(len(rows)):
        r = rows[int(j)]
        for c in r["claims"]:
            if eligible(c, sigs[r["id"]]):
                pool.setdefault(GROUP[c["cls"]], []).append((r, c))
    out = {}
    for iid in sorted(changed):
        queue = pool.get(GROUP[bad[iid][0]["cls"]], [])
        while queue:
            r, c = queue.pop()
            if r["id"] in out:
                continue
            t = edit(r, [c], scorer(r["id"]))
            if t != r["draft"]:
                out[r["id"]] = t
                break
    return out
