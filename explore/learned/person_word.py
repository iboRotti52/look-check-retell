"""Check and Retell for the word of a person (protocol, "Kişi sorusu ana sistemde"): is this the word that people use here?

    Doubt   the caption names one person, as man, woman, boy or girl (or guy, lady, gentleman); of these four words the eye gives the caption's word less than LOW and a rival at least HIGH, and at least USE of the people would write that rival
    Repair  Check knows the better word, so it is written, with the pronouns that point to it; nothing else changes
CPU: the shares come from the word eye that verb_system.py uses (learned/rival). LOW, HIGH and USE are those of verb_system.py, not tuned here. Only captions that have no doubted word or object.
"""
import verb_system as VS
from eye_system import C

WORDS = ("man", "woman", "boy", "girl"); FORMS = dict(man="man", guy="man", gentleman="man", woman="woman", lady="woman", boy="boy", girl="girl"); OTHERS = {"people", "men", "women", "boys", "girls", "children", "couple", "person", "child", "group"}
MALE, ADULT, LOW, HIGH, USE = {"man", "boy"}, {"man", "woman"}, VS.LOW, VS.HIGH, VS.USE
AFTER_HIM = {"in", "on", "at", "to", "and", "with", "from", "by", "as", "while", "near"}      # "her" before these is "him", else "his"


def doubt(eye, i, text):
    """(word, rival) or None. With several people in the caption the rival may be another of them, so nothing is asked."""
    ws = C.words(text).split(); at = [w for w in ws if w in FORMS]
    if len(at) != 1 or OTHERS & set(ws):
        return None
    p = {w: float(eye.p[i][eye.at[w]]) for w in WORDS}; s = sum(p.values()); r = max((w for w in WORDS if w != FORMS[at[0]]), key=p.get); return (at[0], r) if p[FORMS[at[0]]] < LOW * s and p[r] >= HIGH * s and p[r] >= USE else None


def say(text, word, rival):
    ws = C.words(text).split(); k = ws.index(word); ws[k] = rival
    if k and ws[k - 1] in ({"little", "small"} if rival in ADULT else {"old", "older", "elderly"}):      # no "little man", no "old boy"
        del ws[k - 1]; k -= 1
    if (FORMS[word] in MALE) != (rival in MALE):
        m = dict(he="she", himself="herself", his="her", him="her") if rival not in MALE else dict(she="he", herself="himself", hers="his")
        for j in range(k + 1, len(ws)):
            ws[j] = ("him" if j + 1 == len(ws) or ws[j + 1] in AFTER_HIM else "his") if rival in MALE and ws[j] == "her" else m.get(ws[j], ws[j])
    if k and ws[k - 1] in ("a", "an"):
        ws[k - 1] = "a"
    return " ".join(ws)


def repair(captions, eye, leave):
    """leave: images whose caption has a doubted word or object."""
    return {i: say(t, *d) if i not in leave and (d := doubt(eye, i, t)) else t for i, t in captions.items()}
