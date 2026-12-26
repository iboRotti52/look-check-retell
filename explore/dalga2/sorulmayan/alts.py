"""One question for every word: the caption with one slot changed. Alternatives come from the word eye (the words people would most likely say of this picture, same part of speech and form); numbers get the other numbers. CPU, no label. -> tmp/alts.json, tmp/jobs.json
{set: [[picture, caption, [[slot word, kind, alternative, new caption], ...]], ...]}; sets: census, exam (cocofit, development), random (cocodev, read once)"""
import collections, re, sys
from pathlib import Path
import jobs as Q                       # paths and modules
from jobs import N, P, VS, W, L, J, ROOT, norm
import nltk
from lcr import cache, coco
HERE = Path(__file__).resolve().parent; TOP = 3; NUMBER = ["two", "three", "four", "several"]; SAY = {"NN": "noun", "NNS": "noun", "VBG": "verb", "VBZ": "verb", "VBP": "verb", "VBN": "verb", "JJ": "adjective"}
KEEP = {"middle", "top", "side", "front", "back", "bunch", "group", "couple", "pair", "piece", "kind", "lot", "way", "edge", "background", "close", "closeup", "body", "other", "several", "many", "next", "is", "are", "has", "have", "be", "being"}


def tags_of_vocabulary(names):
    """the usual part of speech of a word, from the human captions of cocofit"""
    C = collections.defaultdict(collections.Counter)
    for k in range(3):
        for i in P.load(f"cocofit{k}"):
            for c in coco.row(i)["captions"]:
                for w, t in nltk.pos_tag(re.findall(r"[a-z]+", c.lower())): C[w][t] += 1
    return {w: C[w].most_common(1)[0][0] for w in names if w in C}


def article(ws):
    return [("an" if ws[k + 1][0] in "aeiou" else "a") if w in ("a", "an") and k + 1 < len(ws) else w for k, w in enumerate(ws)]


def alternatives(E, i, text, pos, metric):
    ws = text.split(); tg = nltk.pos_tag(ws); told = {metric.singular(w) for w in ws} | {W.lemma(w) for w in ws} - {None}; p = E.w[i]; out = []
    order = sorted((n for n in E.at if n[0] != "?" and n in pos), key=lambda n: -p[E.at[n]])
    for k, (w, t) in enumerate(tg):
        if t not in SAY or w in KEEP or len(w) < 3 or w in NUMBER: continue
        got = 0
        for a in order:
            if got == TOP: break
            if pos[a] != t or a in KEEP or metric.singular(a) in told or (W.lemma(a) and W.lemma(a) in told) or a in told: continue
            out.append([w, SAY[t], a, " ".join(article(ws[:k] + [a] + ws[k + 1:]))]); got += 1
    seen = set()
    for c, v in W.counts(text, metric).items():
        for b in range(4):
            s = N.renumber(text, v[2], b) if b not in N.allowed(v) else None
            if s and s != text: out.append([v[2], "number", N.WORD[b], s]); seen |= set(v[2].split())
    for k, w in enumerate(ws):              # a number before a thing that is no COCO object: "two drums"
        if w in ("two", "three", "four") and w not in seen:
            out += [[w, "number", a, " ".join(ws[:k] + [a] + ws[k + 1:])] for a in NUMBER if a != w]
    return out


def main():
    eyes = {}; E = lambda i: eyes.setdefault(i.split("_")[0], None) or eyes.__setitem__(i.split("_")[0], P.Eyes(i.split("_")[0])) or eyes[i.split("_")[0]]
    A = dict(random=[(k["id"], norm(k["LCR"])) for k in L(J / "all_random/key.json")["items"]], census=[(k["id"], norm(k["caption"])) for k in L(J / "census/key.json")], exam=list(dict.fromkeys((e["image"], norm(e["caption"])) for e in L(ROOT / "explore/roots/eylem_sayi/exam.json")["items"])))
    pos = tags_of_vocabulary(E("cocofit0_0000").at); print(collections.Counter(pos.values()).most_common(8)); R = {s: [[i, t, alternatives(E(i), i, t, pos, P.metric)] for i, t in q] for s, q in A.items()}
    cache.save_json(R, HERE / "tmp/alts.json"); G = [[(i, x) for i, t, a in R[s] for x in dict.fromkeys([t, *[b[3] for b in a]])] for s in ("census", "random", "exam")]; cache.save_json(G, HERE / "tmp/jobs.json"); print({s: (len(R[s]), round(sum(len(a) for *_, a in R[s]) / len(R[s]), 1)) for s in R}, [len(g) for g in G])
    for r in R["census"][:4]: print(r[1], [(a[0], a[2]) for a in r[2]])


if __name__ == "__main__": main()
