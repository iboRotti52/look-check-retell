"""Check's second eye, taught by the captions of the data set at hand (protocol, "Flickr8k gözü ana sistemde"). On Flickr8k the system asks both eyes: the one taught by COCO's labels and the one taught by nothing but Flickr8k's own pictures and captions (own_data.py).

    Doubt   where the first eye doubts nothing: the second eye does not believe an object of the draft and the two eyes together (mean of their log-odds) do not believe it either, or it says that people use another word for the one person of the caption
    Repair  the same as everywhere: for an object the captioner tells the picture again (own captions and Look's rewrite; one_repair.py), and now both eyes must believe every object of the new caption; for a person the better word is written (person_word.py)
CPU, from the stored parts of own_data.py. Not for COCO, which this eye does not know.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import one_repair as O  # noqa: E402
import own_data  # noqa: E402
import person_word  # noqa: E402
from lcr import cache  # noqa: E402

sig = lambda v: 1 / (1 + math.exp(-v))
odds = lambda p: math.log(max(p, 1e-9) / max(1 - p, 1e-9))


def table(path):
    z = np.load(path); n = list(map(str, z["names"])); return {str(i): dict(zip(n, map(float, v))) for i, v in zip(z["ids"], z["logits"])}


class Home:
    """What the second eye believes: things {image: {object: logit}}, people {image: {"?man": logit, ...}}"""
    def __init__(self, split):
        (self.w, self.b), E = cache.load_json(HERE / "own_data_belief.json")["things"], own_data.EYE; self.things, self.people = table(E / f"things/learned/tag_{split}.npz"), table(E / f"people/raw/{split}.npz")

    def there(self, i, o):
        return sig(self.w * self.things[i][o] + self.b)

    def together(self, i, o, E):
        """the mean log-odds of both eyes; below 0 they doubt the object"""
        return (odds(E.B(E.seen[i][o])) + odds(self.there(i, o))) / 2

    def person(self, i, text):
        """(word, rival): the shares among those who write this word or a rival, asked as the eye was taught"""
        ws = O.C.words(text).split(); at = [w for w in ws if w in person_word.FORMS]
        if len(at) != 1 or person_word.OTHERS & set(ws):
            return None
        p = {w: sig(self.people[i][f"?{w}"]) for w in person_word.WORDS}; own = person_word.FORMS[at[0]]; r = max((w for w in p if w != own), key=p.get); return (at[0], r) if p[own] < person_word.LOW and p[r] >= person_word.HIGH else None


def retold(stem, E):
    """The pictures whose draft the second eye had told again."""
    h, D = Home(stem.split("-")[0]), cache.load_json(own_data.OUT / f"own_things/sys_{stem}.json")["doubted"]; return {i for i, v in D.items() if h.together(i, v["word"], E) < 0}


def repair(stem, captions, raw, leave, E, home=None, things=None, look="re_look", plain=False, people=True):
    """captions: the system so far; leave: images whose draft the first eye doubted. {image: caption}. The controls: look=None or "re_else" instead of Look's rewrite, plain: the most probable believed caption, people=False: no question about persons."""
    home = home or Home(stem.split("-")[0]); D = things if things is not None else cache.load_json(own_data.OUT / f"own_things/sys_{stem}.json")["doubted"]; idf, out = cache.load_json(HERE / "say_idf.json"), dict(captions)
    for i, t in captions.items():
        if i in leave:
            continue
        if i in D and home.together(i, D[i]["word"], E) < 0:
            v = D[i]; edit = v["edits"].get(look); ok = E.ok(i, raw[i]); both = lambda c: ok(c) and all(home.there(i, o) >= .5 for o in set(E.metric.mentions(c)) - {"orange"}); out[i] = O.choose(v["pool"] | ({edit: v["lp"][edit]} if edit else {}), both, None if plain else E.use(i), idf) or t
        elif people and O.C.words(t) == O.C.words(raw[i]) and (d := home.person(i, t)):
            out[i] = person_word.say(t, *d)
    return out
