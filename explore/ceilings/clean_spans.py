"""Proposed patch for lcr/subtract.candidates, compared with the current rule under the same stand-in scorer (B_fit, no BLIP).
A cut must remove a whole phrase: it ends right after the claimed noun (plus 'in its mouth', 'of a ...') and starts where a phrase starts.
So the words left and right of the cut are never glued into a new phrase; a claim that is the subject keeps the draft."""
from subtract_review import *
DET = {"a", "an", "the", "his", "her", "its", "their", "some", "another", "one", "two", "three", "four", "several"}
P2 = PREP | {"to", "past", "inside", "outside", "above", "below", "beside", "off", "for", "without", "during", "like"}
PARTS = {"wearing", "holding", "carrying", "riding", "playing", "throwing", "catching", "eating", "reading", "smoking", "pushing", "pulling", "using", "chasing", "hitting", "kicking", "climbing", "driving"}
BE = {"is", "are", "was", "were"}
def clean(text, cls):
    ws = claims.words(text); tg = [t for _, t in nltk.pos_tag(ws)]; hits = [i for i, w in enumerate(ws) if claims.word_class(w) == cls]
    if len(hits) != 1: return {}
    at_ = hits[0]
    if at_ + 1 < len(ws) and tg[at_ + 1] in ("NN", "NNS"): return {}                           # modifier or mis-tagged compound
    s = at_
    while s and ws[s-1] not in P2 | BE | {"and", "while", "with"} and (ws[s-1] in DET or tg[s-1][:2] in ("JJ", "NN", "CD") or tg[s-1] in ("VBN",)) :
        s -= 1
        if ws[s] in DET: break
    if s and ws[s-1] == "and" and tg[s-2][:2] in ("JJ", "NN") and ws[s] not in DET: return {}  # 'red and white shirt' not parsed safely
    if s == 0: return {}                                                                       # subject
    e = at_ + 1
    if ws[e:e+3] and ws[e:e+1] == ["in"] and len(ws) > e + 2 and ws[e+1] in ("its", "his", "her", "their") and ws[e+2] in ("mouth", "hand", "hands"): e += 3
    st = set(); k = s
    if ws[k-1] == "and": st.add(k-1)
    else:
        while k and ws[k-1] in P2 | {"front", "next", "top", "side"}: k -= 1
        if k < s: st.add(k)
        elif ws[k-1] in PARTS: st.add(k-1)
        if k and ws[k-1] in PARTS and k < s: st.add(k-1)
    out = {}
    for b in st:
        l, r = ws[:b], ws[e:]
        if l and l[-1] in BE: l = l[:-1] if not r or r[0] in {"and"} | P2 else l
        if l and l[-1] == "and": l = l[:-1]
        if r and r[0] == "and":
            if len(r) > 1 and r[1] in PARTS | {"is", "are"}: r = r[1:] if l and l[-1] not in BE and r[1] in BE else r
            elif b > 0 and ws[b] in P2 | PARTS: l = l + [ws[b]]; r = r[1:]                     # 'in a hat and scarf' -> 'in scarf'
        t = l + r
        if len(t) >= 3 and t[-1] not in subtract.DANGLING | P2 and {c.cls for c in claims.extract_from_words(t)} <= {c.cls for c in claims.extract(text)} - {cls}: out[" ".join(t)] = len(ws) - len(t)
    return out
if __name__ == "__main__":
    old = subtract.candidates; fit = [r for r in rec if part[r["id"]] == "fit"]; M = dict(json.load(open(config.RESULTS / "retell_belief.json")), arbiter=TM); share = {i: v["sample"] for i, v in cons.items()}
    for gate in ("S-s4", "S-bel"):
        E = [(r, b) for r in fit if (b := subtract.flagged(r, sig[r["id"]], share[r["id"]], M, gate))]
        for name, fn in (("current", old), ("phrase cuts", clean)):
            subtract.candidates = fn; X_ = [(r["draft"], subtract.edit(r, b, lm)) for r, b in E]; X_ = [(d, t) for d, t in X_ if t != d]
            print(f"\n{gate} {name}: flagged {len(E)} changed {len(X_)}, auto-flagged defects {sum(bool(defects(d,t)) for d,t in X_)}, kept < half {sum(len(t.split()) < .5*len(claims.words(d)) for d,t in X_)}")
            if fn is clean:
                for n in np.random.default_rng(1).permutation(len(X_))[:40]: print("  ", X_[n][0], "=>", X_[n][1])
