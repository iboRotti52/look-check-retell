"""The whole system from the stored parts of one stem (CPU, no label): eye_system.py -> verb_system.py.

    draft -> real words -> objects: Look's place, cut, own captions; of those that Check believes the one that fits the picture best (choice.py) -> actions, only where no object was repaired -> the same thing said twice is said once (once.py)
rows(stem): {row: {image: caption}}. "system" is the whole, "first" takes the first believed repair in a fixed order, "no_action" leaves the action step out, "twice" the last one; the controls of eye_system.py keep their names.
(tell_system.py, which tells the captioner the right object, failed the blind judge and is no part of it.)
"""
import choice
import eye_system as Y
from lcr import cache
from once import once


def actions(base, repairs):
    """base with the action repairs. Applied only to the very caption that the action step saw, so a caption that another repair changed is left alone."""
    return base | {i: v["tell"] for i, v in repairs.items() if v["tell"] and v["tell"] != v["draft"] and Y.C.words(base[i]) == v["draft"]}


def rows(stem):
    """Every row gets the same action step and the same last step: a control differs from the system in one thing only."""
    R = choice.rows(stem, Y.captions(stem)); V = cache.load_json(Y.OUT / f"verb_{stem}.json"); A = {a: actions(c, V) for a, c in R.items()} | dict(no_action=R["system"]); return {a: {i: once(t) for i, t in c.items()} for a, c in A.items()} | dict(twice=A["system"])
