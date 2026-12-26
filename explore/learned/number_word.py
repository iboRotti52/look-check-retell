"""Check and Retell for a stated number (protocol, ""two" → three/several, son sınav"): two dogs, or more?

    Doubt   the caption says "two" of people, animals or things that Check knows by name, and of the words that people write here "three", "several" or "group" is more frequent than "two" (word eye, learned/rival)
    Repair  "three" or "several", whichever people write more; nothing else changes
"a dog" is no statement about a number (repairing it helped as often as it hurt), nor are "a couple of" and "a pair of". CPU, no new model and no constant. Only captions that were not told again. Two blind rounds: 36 better / 10 worse, then 51 / 5 on pictures never used before (protocol, 25 Dec).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "roots/eylem_sayi")]
import words as W  # noqa: E402
from eye_system import C  # noqa: E402

FLOOR = .01                                                                     # keeps the odds finite, as when the rule was judged


def doubt(eye, i, text, metric):
    """(the counted phrase, the better number) or None"""
    p = lambda w: float(eye.p[i][eye.at[w]]) if w in eye.at else 0.
    if max(p("three"), p("several"), p("group")) + FLOOR <= p("two") + FLOOR:
        return None
    for n, open_, phrase in W.counts(C.words(text), metric).values():
        ws = phrase.split()
        if n == 2 and not open_ and ws[0] == "two" and " + " not in phrase and (one := "person" if ws[-1] == "people" else metric.singular(ws[-1])) != ws[-1] and ws[-1] in eye.at and one in eye.at:
            return phrase, "three" if p("three") >= p("several") else "several"


def say(text, phrase, number):
    return C.words(text).replace(phrase, number + phrase[3:], 1)


def repair(captions, eye, metric, leave):
    """leave: images whose caption has a doubted word or object."""
    return {i: say(t, *d) if i not in leave and "two" in t.lower() and (d := doubt(eye, i, t, metric)) else t for i, t in captions.items()}
