"""The whole system from the stored parts of one stem (CPU, no label): eye_system.py -> verb_system.py -> one_repair.py.

    draft -> Check doubts a word or an object -> one repair (one_repair.py); it doubts only an action -> the captioner says the believed verb and goes on (verb_system.py) -> the same thing said twice is said once (once.py)
rows(stem): {row: {image: caption}}. "system" is the whole; no_look, elsewhere, pool and no_object are its controls (one_repair.py).
"chain" is the older system with a repair of its own for every kind of doubt, "words" that chain without its object part (the registered comparison), "rand" the chain with a random object doubted instead.
"""
import eye_system as Y
import one_repair
from lcr import cache
from once import once


def actions(base, repairs):
    """base with the action repairs. Applied only to the very caption that the action step saw, so a caption that another repair changed is left alone."""
    return base | {i: v["tell"] for i, v in repairs.items() if v["tell"] and v["tell"] != v["draft"] and Y.C.words(base[i]) == v["draft"]}


def rows(stem):
    R = Y.captions(stem); V = cache.load_json(Y.OUT / f"verb_{stem}.json"); A = {a: actions(c, V) for a, c in one_repair.rows(stem).items()} | {b: actions(R[a], V) for a, b in dict(system="chain", words="words", rand="rand").items()}; return {a: {i: once(t) for i, t in c.items()} for a, c in A.items()}
