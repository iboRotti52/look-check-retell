"""Pre-result review of lcr/subtract.py on half-B *fit* drafts (B_cal is left alone: its outputs will be judged blind).
The scorer is a stand-in: an interpolated trigram model of half-A references (text only, no image). It is NOT BLIP; it shows
which bad cuts the candidate rules let through and how the 'fewest words within DELTA' rule behaves under a plausible scorer."""
from common import *
from collections import Counter
import re, nltk
from lcr import subtract, data
perm = np.random.default_rng(config.SPLIT_SEED).permutation(6000)[:3000]
c1, c2, c3 = Counter(), Counter(), Counter()
for j in perm:
    for t in _refs_all[int(j)] if "_refs_all" in globals() else refs(f"train_{int(j):04d}"):
        w = ["<s>", "<s>", *claims.words(t), "</s>"]
        c1.update(w[2:]); c2.update(zip(w[1:], w[2:])); c3.update(zip(w, w[1:], w[2:]))
h2, h1 = Counter(), Counter()
for (a, b, _), n in c3.items(): h2[a, b] += n
for (a, _), n in c2.items(): h1[a] += n
N = sum(c1.values())
def lm(texts):
    out = []
    for t in texts:
        w = ["<s>", "<s>", *claims.words(t), "</s>"]
        out.append(np.mean([np.log(.6 * c3[a, b, c] / max(h2[a, b], 1) + .3 * c2[b, c] / max(h1[b], 1) + .1 * (c1[c] + .1) / (N + 1e3)) for a, b, c in zip(w, w[1:], w[2:])]))
    return np.array(out)
V = {"is", "are"}
PREP = set("in on at with by of from near over under into onto through behind around across along off down up toward against between after before".split())
def defects(d, t):
    w = t.split(); g = [x for _, x in nltk.pos_tag(w)]; o = []
    if w[0] not in ("a", "an", "the", "two", "three", "four", "several", "some", "many", "people", "young", "children", "men", "man", "one", "little", "women", "dogs", "group") or g[0][0] in "VI": o.append("subject lost")
    if re.search(r"\b(a|an|the)( \w+)? (in|on|at|is|are|with|and|of|next|through|over|near|while|to|by|from|into|its|his|her)\b", t) and any(w[i] in ("a", "an", "the") and (w[i+1] in PREP | V | {"and", "next", "while", "to", "its", "his", "her"}) for i in range(len(w) - 1)): o.append("article without noun")
    if any(a in PREP and b in PREP | V | {"and", "while"} and (a, b) not in {("out", "of"), ("off", "of"), ("up", "in"), ("up", "to"), ("down", "in"), ("up", "at"), ("up", "on"), ("down", "on")} for a, b in zip(w, w[1:])): o.append("preposition without object")
    if w[-1] in PREP | {"to", "some", "two", "another", "very", "that", "who", "what", "out", "off"} or g[-1] in ("JJ", "DT", "CD", "PRP$"): o.append("ends dangling")
    if re.search(r"\b(in|with|holding|carrying|wearing|catching|has) (its|his|her|their) (mouth|hand|hands)\b", t) and re.search(r"\w (a|an|the|its|\w+) ?\w* in (its|his|her) mouth", d) and not re.search(r"(holding|carrying|with|catching|has|holds|carries) (a|an|the|its|something|\w+ )", t): o.append("'in its mouth' orphaned")
    return o
if __name__ == "__main__":
    fit = [r for r in rec if part[r["id"]] == "fit"]; M = dict(json.load(open(config.RESULTS / "retell_belief.json")), arbiter=TM)
    share = {i: v["sample"] for i, v in cons.items()}
    print("drafts", len(fit)); el = [(r, c) for r in fit for c in r["claims"] if subtract.eligible(c, sig[r["id"]])]
    nc = [len(subtract.candidates(r["draft"], c["cls"])) for r, c in el]; print("eligible claims", len(el), "no candidate", sum(n == 0 for n in nc), "median candidates", np.median(nc))
    multi = [(r, c) for r, c in el if sum(claims.word_class(w) == c["cls"] for w in claims.words(r["draft"])) > 1]; print("class named twice or more:", len(multi))
    for gate in subtract.GATES:
        E = [(r, b) for r in fit if (b := subtract.flagged(r, sig[r["id"]], share[r["id"]], M, gate))]; C = Counter(); ex = {}; ch = lost = big = 0; allx = []
        for r, b in E:
            t = subtract.edit(r, b, lm)
            if t == r["draft"]: continue
            ch += 1; D = defects(r["draft"], t); C.update(D or ["no flag"]); allx.append((r["draft"], t, D))
            gone = {c.cls for c in claims.extract(r["draft"])} - {c.cls for c in claims.extract(t)} - {x["cls"] for x in b}; lost += bool(gone)
            big += len(t.split()) < .5 * len(claims.words(r["draft"]))
        print(f"\n{gate}: flagged images {len(E)} changed {ch} | also lost another claim {lost} | kept < half the words {big} | {dict(C)}")
        if gate in ("S-s4", "S-bel"):
            for n in np.random.default_rng(1).permutation(len(allx))[:45]: d, t, D = allx[n]; print("  ", d, "=>", t, D or "")
