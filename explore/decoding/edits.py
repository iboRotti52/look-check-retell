"""Phrase-span edits of a caption: drop the smallest phrase that carries one object claim. No model needed."""
import nltk

from common import claims

NP = {"DT", "JJ", "JJR", "JJS", "NN", "NNS", "NNP", "NNPS", "PRP$", "CD", "VBN", "POS"}
CARRY = {"wearing", "holding", "carrying", "with", "using", "chasing", "playing"}
DANGLING = {"a", "an", "the", "is", "are", "and", "of", "in", "on", "with", "to", "at", "middle", "side", "edge", "front"}


def span(ws, i):
    """(start, end) word span to delete for the claim word at i; None if it is a subject or cannot be cut safely."""
    tags = [t for _, t in nltk.pos_tag(ws)]
    e, s = i + 1, i
    while s and tags[s - 1] in NP and ws[s - 1] not in CARRY:
        s -= 1
    if s > 1 and ws[s - 1] == "and" and tags[s - 2] == "JJ" and tags[s].startswith("JJ"):     # 'a red and blue shirt'
        s -= 1
        while s and tags[s - 1] in NP and ws[s - 1] not in CARRY:
            s -= 1
    if not s:
        return None
    if ws[s - 1] == "and":
        return s - 1, e                                                  # 'X [and Y]'
    if ws[s - 1] == "of" and s > 2 and ws[s - 2] in ("middle", "side", "edge", "top", "front", "back"):
        s -= 2 + (ws[s - 3] == "the")                                    # 'in [the middle of] the road'
    elif e + 1 < len(ws) and ws[e] == "and" and tags[e + 1] in NP:
        return s, e + 1                                                  # 'in [X and] Y'
    if not s or (tags[s - 1] not in ("IN", "TO", "RP") and ws[s - 1] not in CARRY):
        return None
    s -= 1
    while s and (tags[s - 1] in ("IN", "RP", "RB", "TO") or ws[s - 1] in ("next", "front", "top", "wearing", "dressed", "covered")):
        s -= 1
    if e + 2 < len(ws) and ws[e:e + 2] == ["in", "its"]:                 # 'holding a stick [in its mouth]'
        e += 3
    return s, e


def claim_index(ws, cls):
    return next((c.index for c in claims.extract_from_words(ws) if c.cls == cls), None)


def drop_phrase(text, cls):
    """'a man in a red shirt and jeans runs' -> 'a man in jeans runs'; None when there is no safe cut."""
    ws = claims.words(text)
    i = claim_index(ws, cls)
    sp = None if i is None else span(ws, i)
    if sp is None:
        return None
    out = ws[:sp[0]] + ws[sp[1]:]
    if out and out[-1] == "and":
        out = out[:-1]
    if len(out) < 4 or out[-1] in DANGLING or any(a == "and" and b in ("is", "are", "in", "on") for a, b in zip(out, out[1:])):
        return None
    new = " ".join(out)
    return None if cls in {c.cls for c in claims.extract(new)} else new


def drop_all(text, classes):
    """Drop every listed class whose phrase can be cut; None if nothing changed."""
    t = text
    for c in classes:
        t = drop_phrase(t, c) or t
    return None if t == text else t
