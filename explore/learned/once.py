"""Say it once: a caption that tells the same thing twice ("a pizza with mushrooms and mushrooms on it") loses the second mention.
Text only: no model, no threshold, no picture. Last step of the system, after all repairs (and it can only ever remove a repeated phrase, so the set of objects stays the same).

    once(caption): "X and X" -> "X", X = one to five words, articles before the two may differ.
Left alone: X followed by another noun (a compound: "toilet and toilet paper"); X and X as a subject with its verb ("a cat and a cat play": two animals, dropping one breaks the verb); people told apart afterwards ("a man and a man in a hat"); "on and on".
"""
import re
import sys
from pathlib import Path

import nltk

sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
from lcr import claims  # noqa: E402, F401      # puts the tagger of the project on the path of nltk

ART = {"a", "an", "the", "his", "her", "its", "their", "some"}
PLACE = {"", "on", "in", "at", "of", "with", "next", "near", "nearby", "by", "under", "over", "behind", "beside", "inside", "outside", "from", "for", "to", "and", "while"}
APART = {"in", "with", "wearing", "holding", "who", "that"}
PEOPLE = {"man", "woman", "boy", "girl", "child", "person", "men", "women", "player", "kid", "lady", "guy"}


def once(text):
    raw = text.split(); w = [re.sub(r"[^a-z0-9]", "", x.lower()) for x in raw]; tags = [t for _, t in nltk.pos_tag([x or "." for x in w])]
    for k, x in enumerate(w):
        b = k + 1 + (k + 1 < len(w) and w[k + 1] in ART)
        for n in range(5, 0, -1) if x == "and" else ():
            X = w[b:b + n]
            if len(X) < n or k < n or w[k - n:k] != X or not any(t.startswith("NN") for t in tags[k - n:k] + tags[b:b + n]):
                continue
            after = w[b + n] if b + n < len(w) else ""; subject = not [y for y in w[:k - n] if y not in ART]; compound = b + n < len(w) and after and tags[b + n].startswith("NN") and after not in PLACE
            if compound or subject and after not in PLACE or X[-1] in PEOPLE and after in APART:
                break
            end = raw[b + n - 1]; head = raw[:k - 1]; a = k - n - (k > n and w[k - n - 1] in ART)      # a: where the first mention begins
            if a and raw[a - 1].endswith(","):                # "eggs, sausages, and sausages" -> "eggs and sausages"
                head = [*raw[:a - 1], raw[a - 1][:-1], "and", *raw[a:k - 1]]
            return once(" ".join([*head, raw[k - 1].rstrip(",") + end[len(end.rstrip(".,")):], *raw[b + n:]]))
    return text
