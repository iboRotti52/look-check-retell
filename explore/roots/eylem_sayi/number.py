"""Number words corrected from the boxes the system already has (eye head on OWLv2 proposals). No GPU, no new model of images.

    python explore/roots/eylem_sayi/number.py run         # cocofit beam and n1, model out of fold by image -> number_edits.json
    python explore/roots/eylem_sayi/number.py score       # proxies: agreement with the human numbers, CIDEr -> number.json
The small model learns which number word people write for the boxes of a class: 1, 2, 3, several. An edit changes one number word (and the noun's form) when another number is K times likelier.
"""
import re
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import learn as Q
import signals as S
import words as W
from lcr import cache, coco

HERE = S.HERE_JSON.parent; WORD = ("a", "two", "three", "several")
PLURAL = dict(man="men", woman="women", person="people", child="children", sheep="sheep", policeman="policemen", fireman="firemen", foot="feet", knife="knives", loaf="loaves", mouse="mice", goose="geese", tie="ties", movie="movies", cookie="cookies", pie="pies", snowman="snowmen", fisherman="fishermen", cowboy="cowboys")
SINGULAR = {v: k for k, v in PLURAL.items()}
plural = lambda w: PLURAL.get(w) or (w[:-3] + "men" if w.endswith("man") else w[:-1] + "ies" if w.endswith("y") and w[-2] not in "aeiou" else w + "es" if re.search(r"(s|x|ch|sh)$", w) else w + "s")
singular = lambda w: SINGULAR.get(w) or (w[:-3] + "man" if w.endswith("men") else w[:-3] + "y" if w.endswith("ies") else w[:-2] if re.search(r"(ss|x|ch|sh|us)es$", w) else w[:-1] if w.endswith("s") else w)
QUANT = r"(?:a (?:large |small |big |whole )?(?:group|herd|bunch|flock|couple|pair|crowd|lot|number|row|variety) of|the|a few|a lot of|lots of|many|some|several|two|three|four|five|six|seven|eight|both|an|a|one)"
bucket = lambda v: 3 if v[1] and v[0] >= 3 or v[0] > 3 else v[0] - 1


def allowed(v):
    """Buckets that make the stated number true."""
    return (1, 2, 3) if v[1] and v[0] == 2 else (2, 3) if v[1] else (min(v[0], 4) - 1,)


def renumber(text, phrase, new):
    """The caption with the one noun phrase of a claim ("two brown dogs") put into number `new` (0..3), or None."""
    m = re.search(rf"\b(?:{QUANT} )?{re.escape(phrase)}\b", text) if not phrase.startswith(("a ", "an ", "the ", "one ")) else re.search(rf"\b{re.escape(phrase)}\b", text)
    if not m or " + " in phrase or re.match(r"(his|her|its|their|this|each)\b", phrase):
        return None
    if not re.match(QUANT + r"\b", m.group()) and (text[:m.start()].split() or ["with"])[-1] not in {"with", "of", "on", "and", "in", "near", "under", "at", "by", "behind"}:
        return None                                                 # "black leather couches": no place for a number word
    part = m.group(); q = re.match(rf"{QUANT}\b", part); body = part[q.end():].strip() if q else part; adj = re.match(r"(?:(?:large|small|big|whole) )?(?:group|herd|bunch|flock|couple|pair|crowd|lot|number|row) of ", body); body = body[adj.end():] if adj else body; head = m.start()
    if adj:                                                         # "a group" stood before the phrase
        b = re.search(r"\b(?:a |the )?(?:large |small |big |whole )?$", text[:head]); head = b.start() if b else head
    ws = body.split()
    if not ws:
        return None
    many = ws[-1] in SINGULAR or ws[-1].endswith("men") or (ws[-1].endswith("s") and not ws[-1].endswith(("ss", "bus"))) or ws[-1] in ("sheep", "people")
    ws[-1] = singular(ws[-1]) if new == 0 and many else plural(ws[-1]) if new and not many else ws[-1]; det = ("an" if ws[0][0] in "aeiou" else "a") if new == 0 else WORD[new]; tail = text[m.end():]
    if head == 0 or text[:head].strip() in ("the",):                  # the subject: its verb follows
        t = re.match(r"( (?:in|on|with|and|of|wearing|at)\b.*?)?( is| are| has| have| was| were|" + "|".join(f" {w}" for w in sorted({w for w in re.findall(r"[a-z]+", tail) if W.lemma(w) and not w.endswith(("ing", "ed"))}, key=len, reverse=True) or ["~"]) + r")\b", tail)
        if t and (t.group(1) is None or " and " not in t.group(1)):
            v = t.group(2).strip(); be = {"is": "are", "has": "have", "was": "were"}; back = {b: a for a, b in be.items()}; third = lambda x: x + "es" if re.search(r"(s|x|ch|sh|o)$", x) else x[:-1] + "ies" if x.endswith("y") and x[-2] not in "aeiou" else x + "s"
            w = be.get(v, v if v in back else (W.lemma(v) if v.endswith("s") else v)) if new else back.get(v, v if v in be or v.endswith("s") else third(v)); tail = (t.group(1) or "") + " " + w + tail[t.end():]
        if new and re.search(r"\b(its|his|her)\b", tail) and re.match(r"(a|an|one|the)\b", part):
            tail = re.sub(r"\b(its|his|her)\b", "their", tail)
    out = text[:head] + det + " " + " ".join(ws) + tail
    return re.sub(r"\s+", " ", out).strip()


def row(q, c, v):
    """Boxes and the number the captioner stated: its own word is evidence too."""
    return Q.features(q, c == "person") + [bucket(v), float(v[1]), float(v[0])]


def run():
    """One model per fold: (boxes, stated number of one of our captions) -> number word of each human who counts that class."""
    ids = [f"cocofit{k}_{n:04d}" for k in range(3) for n in range(1000)]; B = S.detected(ids); fold = dict(zip(ids, np.random.default_rng(415).integers(0, 5, len(ids)))); F = {s: W.finals(s) for s in ("beam", "n1", "n2")}; m = F["beam"][1]; out = []; hum = {i: [W.counts(t, m) for t in coco.row(i)["captions"]] for i in ids}
    J = [(src, i, c, v, row(B[i][c], c, v)) for src, (C, _) in F.items() for i in ids for c, v in W.counts(C[i], m).items() if B[i].get(c)]
    D = [(fold[i], x, bucket(h[c])) for _, i, c, v, x in J for h in hum[i] if c in h and not (h[c][1] and h[c][0] == 2)]; Df, Dx, Dy = np.array([d[0] for d in D]), np.array([d[1] for d in D]), np.array([d[2] for d in D]); print(len(D), "pairs of a claim and a human number")
    for f in range(5):
        g = HistGradientBoostingClassifier(max_iter=150, learning_rate=.06, max_leaf_nodes=12, min_samples_leaf=60, random_state=0).fit(Dx[Df != f], Dy[Df != f]); T = [j for j in J if fold[j[1]] == f and j[0] != "n2"]
        for (src, i, c, v, _), p in zip(T, g.predict_proba(np.array([j[4] for j in T]))):
            old = F[src][0][i]; ok = allowed(v); best = max((b for b in range(4) if b not in ok), key=lambda b: p[b]); out.append(dict(image=i, source=src, cls=c, stated=list(v), p=p.round(4).tolist(), p_stated=round(float(sum(p[b] for b in ok)), 4), best=int(best), p_best=round(float(p[best]), 4), old=old, new=renumber(old, v[2], best)))
    cache.save_json(out, HERE / "number_edits.json"); print(len(out), "claims")


def chosen(T, K):
    """One edit per caption: the claim whose other number is K times likelier than the stated one."""
    best = {}
    for t in T:
        r = t["p_best"] / (t["p_stated"] + .01)
        if r >= K and t["new"] and t["new"] != t["old"] and r > best.get((t["source"], t["image"]), (0,))[0]:
            best[t["source"], t["image"]] = (r, t)
    return [t for _, t in best.values()]


def score():
    T = cache.load_json(HERE / "number_edits.json"); m = W.chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = W.L.ev(); R = {}
    for src in ("beam", "n1"):
        C, _ = W.finals(src); man = {i: coco.row(i) for i in C}; a = ev(C, C, man, m)[:, 0]
        for K in (1, 1.5, 2, 3, 5, 8):
            E = chosen([t for t in T if t["source"] == src], K); agree = lambda t, buckets: [bucket(q) in buckets or (q[1] and q[0] == 2 and set(buckets) & {1, 2, 3} != set()) for x in coco.row(t["image"])["captions"] if (q := W.counts(x, m).get(t["cls"]))]
            o, n = np.array([np.mean(x) if (x := agree(t, allowed(t["stated"]))) else np.nan for t in E]), np.array([np.mean(x) if (x := agree(t, (t["best"],))) else np.nan for t in E]); b = ev(C | {t["image"]: t["new"] for t in E}, C, man, m)[:, 0]; d = b - a; ci = np.quantile(d[np.random.default_rng(415).integers(0, len(d), (2000, len(d)))].mean(1), [.025, .975])
            R[f"{src} K={K}"] = dict(edited=len(E), better=int((n > o).sum()), worse=int((n < o).sum()), agree_old=round(float(np.nanmean(o)), 3), agree_new=round(float(np.nanmean(n)), 3), CIDEr=[round(float(a.mean()), 4), round(float(b.mean()), 4)], CIDEr_gain=ci.round(4).tolist()); print(src, K, R[f"{src} K={K}"])
    cache.save_json(R, HERE / "number.json")


def exam():
    """The same out-of-fold beliefs on the AI-read exam."""
    T = {(t["image"], t["source"], t["cls"]): t for t in cache.load_json(HERE / "number_edits.json")}; E = [e for e in cache.load_json(S.HERE_JSON)["items"] if e["label"] != "unclear" and e["kind"] == "count" and (e["image"], e["source"], e["cls"]) in T]; R = {}; q = [T[e["image"], e["source"], e["cls"]] for e in E]; y = [e["label"] == "right" for e in E]
    S.show("exam: P(stated) from boxes and the statement", [t["p_stated"] for t in q], y, [e["image"] for e in E], R)
    for K in (1, 2, 3, 5):
        S.flag(f"exam: another number {K} times likelier", [t["p_best"] >= K * (t["p_stated"] + .01) for t in q], y, R)
    [print(e["sheet"], e["label"], e["better"], "|", t["p"], t["old"], "=>", t["new"]) for e, t in zip(E, q) if t["p_best"] >= t["p_stated"] + .01]; cache.save_json(R, HERE / "number_exam.json")


if __name__ == "__main__":
    coco.register(); dict(run=run, score=score, exam=exam)[sys.argv[1]]()
