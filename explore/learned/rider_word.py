"""Check and Retell for the thing inside a word (protocol, "Kelimenin içindeki nesne"): a skateboarder needs a skateboard, skiing needs skis.

    Doubt   Check does not believe the thing that the word needs (learned/tagger.py, the same threshold as for every object), and believes another of the six things that one rides
    Repair  the word for the one who rides that thing; nothing else changes
CPU, no new model and no constant. Only captions that have no doubted word or object.
"""
from eye_system import C

WHO = dict(skateboard="skateboarder", snowboard="snowboarder", skis="skier", surfboard="surfer", motorcycle="motorcyclist", bicycle="bicyclist")
DO = dict(skateboard="skateboarding", snowboard="snowboarding", skis="skiing", surfboard="surfing", motorcycle="riding a motorcycle", bicycle="riding a bike")
INSIDE = {f: t for t, w in WHO.items() for f in (w, w + "s")} | {w: t for t, w in DO.items() if " " not in w} | dict(cyclist="bicycle", cyclists="bicycle", cycling="bicycle", bicycling="bicycle")


def doubt(p, text):
    """p: {thing: P(there)}. (word, the ridden thing that is there) or None."""
    for w in C.words(text).split():
        if w in INSIDE and p[INSIDE[w]] < .5:
            r = max((t for t in WHO if t != INSIDE[w]), key=p.get); return (w, r) if p[r] >= .5 else None


def say(text, word, rival):
    ws = C.words(text).split(); k = ws.index(word); ws[k] = DO[rival] if word.endswith("ing") else WHO[rival] + "s" * word.endswith("s")
    if k and ws[k - 1] in ("a", "an"):
        ws[k - 1] = "a"                                                         # none of the new words begins with a vowel
    return " ".join(ws)


def repair(captions, belief, leave):
    """belief(i): {thing: P}; leave: images whose caption has a doubted word or object."""
    return {i: say(t, *d) if i not in leave and (d := doubt(belief(i), t)) else t for i, t in captions.items()}
