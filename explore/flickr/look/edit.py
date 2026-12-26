"""Caption edits at the word level: words(text) indices of one coloured noun -> swapped / colour-free text."""
from count import *


def bare(ws, ci, j):
    """drop the colour words (and the 'and' between them) in ws[ci:j]; returns words and the noun's new index"""
    keep = [w for w in ws[ci:j] if w not in COL and w != "and"]; out = ws[:ci] + keep + ws[j:]; i = ci + len(keep)
    if ci and out[ci - 1] in ("a", "an") : out[ci - 1] = "an" if out[ci][0] in "aeiou" else "a"
    return out, i


def swapped(ws, ci, j, new):
    keep = [w for w in ws[ci:j] if w not in COL and w != "and"]; out = ws[:ci] + [new] + keep + ws[j:]
    if ci and out[ci - 1] in ("a", "an"): out[ci - 1] = "an" if new[0] in "aeiou" else "a"
    return out, ci + 1 + len(keep)


text = lambda ws: " ".join(ws).replace("tshirt", "t - shirt")
