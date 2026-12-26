"""Action, relation and number claims of a caption. Hand-made verb list (no tagger on this machine); every rule is here."""
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/learned"), str(ROOT)]
import eye_law as L  # noqa: E402
from lcr import cache, chair, coco  # noqa: E402

BASE = """stand sit play hold ride walk look ski fly drive eat lay do wear surf hang throw sleep skateboard take talk jump wait swing carry run cut pass smile cross drink pull brush cook work prepare travel land put pet parasail kitesurf use watch lick swim come pour paint contain snowboard push help graze go pose feed smoke make overlook pick lead read wash chew write climb windsurf face stick shop dine shake bathe sniff fight paddle wade groom give get sign row burn spray slide clean touch chase reach point serve unpack dance race fold light skate hand hit type wave kick splash perform float kayak nurse bite load bend sail try rest bake crash stretch pitch plow hike park stop pull cover fill surround attach dress decorate catch grind roll blow open drag tie lean relax lie gather herd board wrap crouch kneel compete practice speak listen draw cross check move leap dive celebrate hug kiss fall fix sell buy enjoy approach stare peek peer place set stack top pack arrange display slice show share walk skid balance perch nap doze crawl dig scratch nuzzle roam wander trot gallop gaze yawn bark cuddle snuggle tow haul transport unload arrive depart plug charge tennis bowl bat strike volley return chat converse meet learn study teach adjust apply comb shave dry style trim peel chop mix stir grill fry roast toss flip spin twist hold glide coast rock march line crowd huddle shelter hide seat hang mount scoop squat laugh cry sing""".split()
IRREGULAR = dict(sat="sit", stood="stand", rode="ride", ridden="ride", held="hold", laid="lay", lying="lie", lies="lie", lain="lie", ate="eat", eaten="eat", flew="fly", flown="fly", flies="fly", ran="run", took="take", taken="take", threw="throw", thrown="throw", drove="drive", driven="drive", wore="wear", worn="wear", hung="hang", swung="swing", swam="swim", caught="catch", made="make", cut="cut", drawn="draw", kept="keep", doing="do", does="do", tying="tie", tied="tie", stuck="stick", feeds="feed", fed="feed", taking="take", blown="blow", blew="blow", written="write", led="lead", lit="light", put="put", shown="show")
NOT_VERB = {"top", "light", "board", "bat", "rock", "line", "bowl", "hand", "plug", "park", "sign", "dress", "face", "style", "tennis", "set", "display", "tie", "light", "lights", "bowls", "boards", "signs", "hands", "bats", "rocks", "lines", "tops", "ties", "faces", "dresses", "parks", "slice", "slices", "row", "rows", "stack", "stacks", "do", "drinks", "drink", "crowd", "crowds", "dish", "stops", "stop", "wave", "waves", "race", "store", "racing", "parking", "lighting", "icing", "driveway", "building", "cover", "wrap", "roll", "rolls", "point", "swing", "swings", "show", "shows", "dirt", "top", "worked", "plow", "place", "places", "pitch", "work", "draw", "make", "watch", "hit", "use", "bites", "bite", "ski", "skis", "skate", "look at", "covered", "lit", "pass", "open", "dry", "rest", "put", "meets", "try"}   # nouns in most captions
STATE = {"wear", "contain", "do", "cover", "fill", "surround", "attach", "dress", "decorate", "stop", "make", "take", "go", "get", "use", "come", "give", "face", "try", "have", "set", "place", "stack", "pack", "arrange", "display", "slice", "show", "top", "open", "tie", "light", "wrap", "bake", "line", "seat", "mount", "draw", "roll"}   # no action of its own
NUM = dict(a=1, an=1, one=1, another=1, the=1, his=1, her=1, its=1, this=1, single=1, two=2, both=2, pair=2, couple=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9, ten=10)
MANY = {"several", "some", "many", "group", "bunch", "crowd", "row", "rows", "line", "lot", "lots", "herd", "flock", "pile", "stack", "team", "multiple", "bunches", "groups", "variety", "assortment", "various", "set", "collection", "each", "couples"}
SAME = {"sheep", "broccoli", "scissors", "skis", "food", "people", "cattle", "deer", "fruit", "pants", "glasses"}   # the form does not tell the number
RELATIONS = ["in front of", "on top of", "in the middle of", "on the side of", "at the top of", "in the corner of", "on the edge of", "next to", "attached to", "surrounded by", "covered in", "covered with", "covered by", "filled with", "pulled by", "behind", "under", "underneath", "beside", "between", "near", "into", "through", "over", "around", "above", "below", "against", "across", "along"]
BREAK = {"in", "on", "at", "with", "of", "to", "by", "near", "behind", "under", "from", "is", "are", "while", "that", "for", "over", "into", "through", "as", "around", "and", "next", "out", "it", "down", "up", "being", "or"}
toks = lambda t: re.findall(r"[a-z]+", t.lower())


@lru_cache(None)
def lemma(w):
    """Verb lemma of a word form, or None."""
    if w in NOT_VERB:
        return None
    if w in IRREGULAR:
        return "lay" if IRREGULAR[w] == "lie" else IRREGULAR[w]
    for end, add in (("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e"), ("ies", "y"), ("es", ""), ("s", ""), ("", "")):
        if w.endswith(end) and len(w) > len(end) + 1:
            b = w[:len(w) - len(end)] + add
            b = b if b in BASE else b[:-1] if len(b) > 3 and b[-1] == b[-2] and b[:-1] in BASE else None
            if b:
                return "lay" if b == "lie" else b
    return None


def actions(text):
    ws, out = toks(text), []
    for k, w in enumerate(ws):
        v = lemma(w)
        if v and v not in STATE and not (k and w == v and ws[k - 1] in {"a", "an", "the"}):
            out.append(dict(at=k, word=w, lemma=v, phrase=" ".join(ws[k:k + 5])))
    return out


def relations(text):
    s, out = " ".join(toks(text)), []
    for r in RELATIONS:
        for m in re.finditer(rf"\b{r}\b", s):
            if not any(m.start() < e and m.end() > b for b, e, _ in out):
                out.append((m.start(), m.end(), r))
    return [dict(at=s[:b].count(" "), word=r, lemma=r, phrase=" ".join(s[b:].split()[:len(r.split()) + 3])) for b, e, r in sorted(out)]


def counts(text, metric):
    """{COCO class: (least number stated, open upwards?, the words)} summed over the mentions of the class."""
    ws, out, k = toks(text), {}, 0; sing = [metric.singular(w) for w in ws]
    while k < len(ws):
        pair = " ".join(sing[k:k + 2]); two = pair in metric.double; name = metric.double[pair] if two else sing[k]; end = k + 1 + two
        if name in metric.node:
            c = metric.node[name]; form = ws[end - 1]; plural = form != sing[end - 1] or form in SAME and form in {"people", "sheep", "cattle"}; n = None; j = k - 1
            while j >= 0 and k - j <= 7:
                w = ws[j]
                if w in NUM or w in MANY:
                    n = w; break
                if w in BREAK and not (w == "of" and j and ws[j - 1] in MANY | {"pair", "couple"}) and not (w == "and" and ws[j - 1] not in BREAK and metric.singular(ws[j - 1]) not in metric.node and k - j > 1):
                    break
                if metric.singular(w) in metric.node and j < k - 1:
                    break
                j -= 1
            if n in MANY and not plural and form not in SAME:
                n = None
            if n in {"the", "his", "her", "its"} and plural or n is None and plural:
                v = (2, True)
            elif n in MANY:
                v = (3 if n not in {"some", "each"} else 2, True)
            elif n is None:
                v = (1, None)                                           # bare singular: no number stated
            else:
                v = (NUM[n], False) if (NUM[n] == 1) != plural or form in SAME else ((2, True) if plural else (1, None))
            words = " ".join(ws[max(j, 0) if n else k:end]); a = out.get(c)
            out[c] = (v[0], v[1], words) if a is None else (a[0] + v[0], a[1] if v[1] is None else v[1] or a[1], a[2] + " + " + words)
        k = end
    return {c: v for c, v in out.items() if v[1] is not None}


def finals(src):
    """Final captions of the system on cocofit; beam with whole words only (spelling_fit.json)."""
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); drafts, _, new, *_ = L.load("fit", src, metric); F = drafts | new
    if src == "beam":
        F |= {k.split("|")[1]: L.C.words(v["new"]) for k, v in cache.load_json(L.OUT / "spelling_fit.json").items() if k.startswith("final")}
    return F, metric


if __name__ == "__main__":
    coco.register()
    for src in ("beam", "n1"):
        F, m = finals(src); A = {i: actions(t) for i, t in F.items()}; C = {i: counts(t, m) for i, t in F.items()}; print(src, "captions with an action", sum(map(bool, A.values())), Counter(a["lemma"] for q in A.values() for a in q).most_common(70)); print("count claims", sum(map(len, C.values())), Counter(("open" if v[1] else "exact", v[0]) for q in C.values() for v in q.values()))
        import numpy as np
        for i in np.random.default_rng(1).permutation(sorted(F))[:22]:
            print(F[i], "|", [a["phrase"] for a in A[i]], [r["phrase"] for r in relations(F[i])], C[i])
