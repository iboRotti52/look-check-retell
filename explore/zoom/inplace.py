"""The minimal rewrite: only the doubted phrase may change (PLAN.md, amendment 2)."""
import nltk
from nltk.corpus import wordnet

from rewrite import token_ids
from zoom import claims, subtract, torch
from lcr.vocab import KIND

BEAMS, PREP, DET = 5, subtract.PREP, subtract.DET | {"no", "each", "both"}
NOUN = ("NN", "NNS", "NNP", "NNPS")
tags_of = lambda ws: [t for _, t in nltk.pos_tag(ws)] if ws else []


def slot(ws, cls):
    """(start, end, subject?) of what may change, or None."""
    at = next((c.index for c in claims.extract_from_words(ws) if c.cls == cls), None)
    if at is None or sum(claims.word_class(w) == cls for w in ws) != 1:
        return None
    span = subtract.phrase(ws, tags_of(ws), at)
    if span is None or ws[at + 1:at + 2] in (["of"], ["that"], ["which"], ["who"], ["s"]):
        return None
    if span[0] == 0:
        return (at, at + 1, True) if at else None
    s = span[0]
    if ws[s - 1] == "of":
        return None                                                      # 'a group of [people]'
    while s > 1 and ws[s - 1] in PREP:
        s -= 1
    return s, at + 1, False


def filler(left, new, subject, governed):
    """The words of a beam (without its prefix) that fill the slot, or None. governed: the slot began with a preposition."""
    ws = [*left, *new]; tags = tags_of(ws); i = k = len(left)

    def noun_phrase(k):
        """End of the noun phrase starting at k; k itself if there is none."""
        j, end = k, k
        while j < len(ws) and (ws[j] in DET or tags[j][:2] in ("JJ", "NN", "CD") or tags[j] in ("VBN", "DT", "PRP$")
                               or (ws[j] == "and" and j > k and tags[j - 1][:2] == "JJ" and tags[j + 1:j + 2] == ["JJ"])) and ws[j] not in PREP | subtract.BE:
            if end > k and ws[j] in DET:
                break
            j += 1
            if tags[j - 1] in NOUN:
                end = j
        return end
    if governed:
        while k < len(ws) and ws[k] in PREP:
            k += 1
        if k == i:
            return None                                                   # the beam went on with something else
    end = noun_phrase(k)
    while end > k and ws[end:end + 1] == ["of"]:
        more = noun_phrase(end + 1)
        if more == end + 1:
            return None
        end = more
    if end == k or ws[end - 1] in ("front", "top", "side", "middle", "edge", "back"):
        return None
    return ws[i:end]


def synonyms(word):
    return {l.lower() for s in wordnet.synsets(word, "n") for l in s.lemma_names()}


def join(ws, span, new, cls):
    """The draft with the slot filled, or None if a rule of the amendment refuses it."""
    s, e, subject = span; rest = [*ws[:s], *ws[e:]]; out = [*ws[:s], *new, *ws[e:]]
    t_old, t_new = tags_of(ws), tags_of(out); nouns = [w for w, t in zip(new, t_new[s:s + len(new)]) if t in NOUN]
    if not nouns or cls in {claims.word_class(w) for w in new} or any(
            claims.word_class(w) is None and (ws[e - 1] in synonyms(w) or claims._lemma(ws[e - 1]) in synonyms(claims._lemma(w))) for w in nouns):
        return None
    named = {claims._lemma(w) for w, t in zip(rest, t_old[:s] + t_old[e:]) if t in NOUN}
    here = {claims.word_class(w) for w in nouns} - {None}; there = {claims.word_class(w) for w in rest} - {None}
    if {claims._lemma(w) for w in nouns} & named or any(KIND[c] != "person" for c in here & there):
        return None
    if subject and (claims._lemma(nouns[-1]) != nouns[-1]) != (claims._lemma(ws[e - 1]) != ws[e - 1]):
        return None
    for a, b in zip(out[max(s - 1, 0):s + len(new)], out[max(s, 1):s + len(new) + 1]):
        if a in ("a", "an") and (a == "an") != (b[0] in "aeiou") and not b.startswith(("uni", "ho", "one", "use")):
            return None
    kept = {c.cls for c in claims.extract_from_words(ws)} - {cls}; now = {c.cls for c in claims.extract_from_words(out)}
    if cls in now or not kept <= now:
        return None
    return " ".join(out)


def best_beams_name(texts, left, cls):
    return cls in {claims.word_class(w) for w in claims.words(texts[0])[len(left):]}


def choose(draft, cls, cut, beams, score):
    """beams: decoded texts, best first; score(captions) -> array under the view that wrote them. -> the caption"""
    ws = claims.words(draft); span = slot(ws, cls); fallback = " ".join(claims.words(cut)); draft_ = " ".join(ws)
    if span is None or not beams or best_beams_name(beams, ws[:span[0]], cls):
        return fallback
    left, governed, joined = ws[:span[0]], ws[span[0]] in PREP, []
    for b in beams:
        w = claims.words(b)
        if w[:len(left)] != left:
            continue
        new = filler(left, w[len(left):], span[2], governed); t = new and join(ws, span, new, cls)
        if t and t not in joined:
            joined.append(t)
    if not joined:
        return fallback
    lp = score([*joined, draft_, *([fallback] if fallback != draft_ else [])]); n = len(joined)
    ok = [(lp[j], t) for j, t in enumerate(joined) if lp[j] >= lp[n] - subtract.MAX_DROP]
    if ok and fallback != draft_:
        ok.append((lp[n + 1], fallback))
    return max(ok)[1] if ok else fallback


@torch.no_grad()
def beams(cap, embs, lefts, n=BEAMS):
    """n beams per view, best first. embs: (V, N, 768); lefts: one word list per view, all of one token length."""
    start = torch.tensor([[cap.bos, *token_ids(cap, w)] for w in lefts], device=embs.device)
    out = cap.model.text_decoder.generate(input_ids=start, attention_mask=torch.ones_like(start), eos_token_id=cap.sep, pad_token_id=cap.pad,
                                          encoder_hidden_states=embs, encoder_attention_mask=torch.ones(embs.shape[:2], dtype=torch.long, device=embs.device),
                                          num_beams=n, num_return_sequences=n, do_sample=False, max_new_tokens=30, min_new_tokens=1)
    t = cap.decode(out)
    return [t[k * n:(k + 1) * n] for k in range(len(embs))]
