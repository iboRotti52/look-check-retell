"""The whole system from the stored parts of one stem (CPU, no label): eye_system.py -> verb_system.py -> one_repair.py.

    draft -> Check doubts a word or an object -> one repair (one_repair.py); it doubts only an action -> the captioner says the believed verb and goes on (verb_system.py) -> it doubts the word of a person in a caption without a doubted word or object -> the better word (person_word.py); it doubts the thing inside a word (a skateboarder without a skateboard) and sees another ridden thing -> the word for that (rider_word.py) -> on Flickr8k only: where nothing was doubted, the eye taught by Flickr8k itself is asked too (home_eye.py) -> the same thing said twice is said once (once.py) -> last, "two" of something becomes "three" or "several" where people write that more often here (number_word.py; not in a caption that was told again)
rows(stem): {row: {image: caption}}. "system" is the whole; no_look, elsewhere, pool and no_object are its controls (one_repair.py).
"chain" is the older system with a repair of its own for every kind of doubt, "words" that chain without its object part (the registered comparison), "rand" the chain with a random object doubted instead. Every row gets the last two word steps; "no_person" and "no_rider" are the system without one of them. "no_number" is the system without the last step. On Flickr8k "one_eye" is the system without the second eye; no_look, elsewhere and pool ask it too, with their own way of choosing.
"""
import eye_system as Y
import home_eye
import number_word
import one_repair
import person_word
import rider_word
from lcr import cache
from once import once


def actions(base, repairs):
    """base with the action repairs. Applied only to the very caption that the action step saw, so a caption that another repair changed is left alone."""
    return base | {i: v["tell"] for i, v in repairs.items() if v["tell"] and v["tell"] != v["draft"] and Y.C.words(base[i]) == v["draft"]}


def rows(stem):
    R = Y.captions(stem); V = cache.load_json(Y.OUT / f"verb_{stem}.json"); A = {a: actions(c, V) for a, c in one_repair.rows(stem).items()} | {b: actions(R[a], V) for a, b in dict(system="chain", words="words", rand="rand").items()}; E, K = one_repair.Belief(stem.split("-")[0]), one_repair.doubts(stem)[0]; there = lambda i: {t: E.B(E.seen[i][t]) for t in rider_word.WHO}; person, rider = lambda c: person_word.repair(c, E.eye, K), lambda c: rider_word.repair(c, there, K)
    numbers = lambda S, told: {a: number_word.repair(c, E.eye, E.metric, told) for a, c in S.items()} | dict(no_number=S["system"])      # last, and not where the picture was told again
    A = {a: rider(person(c)) for a, c in A.items()} | dict(no_person=rider(A["system"]), no_rider=person(A["system"])); S = {a: {i: once(t) for i, t in c.items()} for a, c in A.items()}
    if stem.startswith("coco"):                                                 # the second eye does not know COCO
        return numbers(S, K)
    raw = {r["id"]: r["draft"] for r in cache.load_json(Y.P / f"A_{stem}_lcr4.json")}; ask = lambda a, **k: {i: once(t) for i, t in home_eye.repair(stem, S[a], raw, K, E, **k).items()}
    return numbers(S | dict(system=ask("system"), no_look=ask("no_look", look=None), elsewhere=ask("elsewhere", look="re_else"), pool=ask("pool", look=None, plain=True), no_person=ask("no_person", people=False), no_rider=ask("no_rider")), {*K, *home_eye.retold(stem, E)}) | dict(one_eye=numbers(dict(system=S["system"]), K)["system"])
