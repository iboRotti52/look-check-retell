"""LCR-G: training-free Retell. Check's verdict steers the same frozen captioner (docs/RETELL_S4_PROTOKOL.md).

The draft is kept up to its first contradicted word. `replace`: the substitute is written there; `remove`: every
surface form of the contradicted class is banned. The captioner then finishes the sentence, and the caller re-checks
the result with Look + Check and accepts it only if no claim is contradicted (`accept`).
"""
from __future__ import annotations

import numpy as np
import torch

from . import claims
from .vocab import SURFACE_TO_CLASS

VOWELS = "aeiou"


def contradicted(row: dict) -> list[dict]:
    """Claims Check wants changed, in caption order."""
    return sorted((c for c in row["claims"] if c["rec_att"].get("action") in ("replace", "remove")),
                  key=lambda c: c["pos"])


def surfaces(cls: str) -> list[str]:
    forms = [w for w, c in SURFACE_TO_CLASS.items() if c == cls]
    return sorted({f for w in forms for f in (w, w + "s", w + "es")})


def substitute_word(word: str, substitute: str) -> str:
    """The substitute in the number of the word it replaces (`balls` -> `frisbees`)."""
    plural = word not in SURFACE_TO_CLASS and word.endswith("s") and not substitute.endswith("s")
    if not plural:
        return substitute
    return substitute + ("es" if substitute.endswith(("ch", "sh", "x")) else "s")


def article(words: list[str], nxt: str) -> list[str]:
    if words and words[-1] in ("a", "an"):
        words = [*words[:-1], "an" if nxt[0] in VOWELS else "a"]
    return words


def plan(row: dict) -> dict | None:
    """Prefix text, banned classes and the edited claim; None if Check contradicts nothing."""
    bad = contradicted(row)
    if not bad:
        return None
    first = bad[0]
    ws = claims.words(row["draft"])
    at = next(c.index for c in claims.extract(row["draft"]) if c.cls == first["cls"])
    prefix, rec = ws[:at], first["rec_att"]
    if rec["action"] == "replace":
        new = substitute_word(first["word"], rec["substitute"])
        prefix = [*article(prefix, new), new]
    return dict(prefix=" ".join(prefix), action=rec["action"], claim=first["cls"], substitute=rec["substitute"],
                banned=[c["cls"] for c in bad])


@torch.no_grad()
def regenerate(cap, emb: torch.Tensor, p: dict) -> str:
    """Finish the caption from the kept prefix with the banned classes blocked. emb: (577, 768)."""
    ids = cap.tok(p["prefix"], add_special_tokens=False)["input_ids"]
    start = torch.tensor([[cap.bos, *ids]], device=emb.device)
    ban = [cap.tok(w, add_special_tokens=False)["input_ids"] for c in p["banned"] for w in surfaces(c)]
    mask = torch.ones((1, emb.shape[0]), dtype=torch.long, device=emb.device)
    out = cap.model.text_decoder.generate(
        input_ids=start, attention_mask=torch.ones_like(start), eos_token_id=cap.sep, pad_token_id=cap.pad,
        encoder_hidden_states=emb[None], encoder_attention_mask=mask, bad_words_ids=ban,
        num_beams=3, do_sample=False, max_new_tokens=30, min_new_tokens=1)
    return cap.decode(out)[0]


def accept(new_row: dict) -> bool:
    return not contradicted(new_row)


def b1(row: dict) -> str:
    """Rule baseline: write S4's substitute over each replaced word, touch nothing else."""
    ws = claims.words(row["draft"])
    at = {c.cls: c.index for c in claims.extract(row["draft"])}
    edits = [(at[c["cls"]], substitute_word(c["word"], c["rec_att"]["substitute"]))
             for c in contradicted(row) if c["rec_att"]["action"] == "replace"]
    if not edits:
        return row["draft"]
    for i, new in edits:
        ws[:i] = article(ws[:i], new)
        ws[i] = new
    return " ".join(ws)


def random_control(rows: list[dict], eligible, n: int, rng: np.random.Generator, regenerate) -> dict[str, str]:
    """LCR-R: ban one random eligible claim in n random images. Removing objects lowers hallucination rates by itself,
    so a method that picks the right words has to beat this. eligible(row, claim) -> bool; only changed captions count."""
    pool = [(r, [c for c in r["claims"] if eligible(r, c)]) for r in rows]
    pool = [(r, cs) for r, cs in pool if cs]
    out = {}
    for j in rng.permutation(len(pool)):
        if len(out) == n:
            break
        r, cs = pool[int(j)]
        pick = cs[int(rng.integers(len(cs)))]
        acts = [dict(c, rec_att=dict(c["rec_att"], action="remove" if c is pick else "keep", substitute="")) for c in r["claims"]]
        text = regenerate(r["id"], plan(dict(r, claims=acts)))
        if text != r["draft"]:
            out[r["id"]] = text
    return out


def trace(row: dict, text: str, present: set[str]) -> np.ndarray:
    """Automatic proxy over non-person draft claims: [claims, unsupported, repaired, supported, lost]."""
    out = {c.cls for c in claims.extract(text)}
    t = np.zeros(5, int)
    for c in row["claims"]:
        if c["kind"] == "person":
            continue
        ok, gone = c["cls"] in present, c["cls"] not in out
        t += [1, not ok, (not ok) and gone, ok, ok and gone]
    return t
