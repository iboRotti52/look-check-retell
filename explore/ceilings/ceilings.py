"""Exploratory ceilings on B_cal with text-level corrections (no model run). 'wrong' here = reference proxy unless stated.
Correction 'today' = S4 substitute if there is one, else rule deletion of the noun phrase (stand-in for LCR-G's ban)."""
from common import *
from pycocoevalcap.cider.cider import Cider
import nltk
bplus = J("retell_b0plus_s4_lcr4_B_cal_outputs.json")
cal = [i for i in ids if part[i] == "cal"]
LINK = {"a", "an", "the", "his", "her", "its", "their", "some", "two", "three"}
PRE = {"in", "with", "on", "wearing", "holding", "of", "near", "at", "and", "by", "through", "over", "into", "under", "down",
       "behind", "off", "along", "from", "carrying", "next", "to", "front", "up", "around", "across"}
def delete(text, cls):
    ws = claims.words(text); at_ = next((c.index for c in claims.extract(text) if c.cls == cls), None)
    if at_ is None: return text
    tags = [t for _, t in nltk.pos_tag(ws)]; s = at_
    while s > 0 and (tags[s-1][:2] in ("JJ", "NN", "VBN"[:2]) and claims.word_class(ws[s-1]) is None and ws[s-1] not in PRE or ws[s-1] in LINK or ws[s-1] == "and" and tags[s-2][:2] == "JJ"): s -= 1
    while s > 0 and ws[s-1] in PRE: s -= 1
    out = ws[:s] + ws[at_+1:]
    return " ".join(out) if len(out) >= 3 else text
def subst(text, cls, new):
    ws = claims.words(text); at_ = next((c for c in claims.extract(text) if c.cls == cls), None)
    if at_ is None: return text
    w = guided.substitute_word(at_.word, new); ws[:at_.index] = guided.article(ws[:at_.index], w); ws[at_.index] = w
    return " ".join(ws)
def best_ref_sub(i, cls):
    """perfect correction: a same-kind class that references mention, not already in the draft, that OWLv2 supports most"""
    have = {c["cls"] for c in row[i]["claims"]}; k = lambda c: "clothing" if c in CLOTH else KIND[c]
    o = [c for c in count[i] if k(c) == k(cls) and c not in have and KIND[c] != "person"]
    return max(o, key=lambda c: (count[i][c], X[at[i], IX[c]])) if o else None
F = {}
for f in flat(): F.setdefault(f["id"], []).append(f)
def system(detect, correct):
    out = {}
    for i in cal:
        t = row[i]["draft"]
        for f in F.get(i, []):
            if not detect(f): continue
            new = f["sub"] if correct == "today" else best_ref_sub(i, f["cls"])
            t = subst(t, f["cls"], new) if new else delete(t, f["cls"])
        out[i] = t
    return out
s4 = lambda f: f["act"] in ("replace", "remove"); proxy = lambda f: f["n"] == 0
dis = lambda f: f["p"] is not None and f["p"] < .5
tok = lambda s: " ".join(claims.words(s)); gts = {i: [tok(x) for x in refs(i)] for i in cal}
def score(g, name, ret=False):
    c, per = Cider().compute_score(gts, {i: [tok(g[i])] for i in cal})
    n = u = miss = 0; tr = np.zeros(5, int)
    for i in cal:
        for x in claims.extract(g[i]):
            if x.kind == "person": continue
            n += 1; u += x.cls not in count[i]; miss += X[at[i], IX[x.cls]] < tau[IX[x.cls]]
        tr += guided.trace(row[i], g[i], set(count[i]))
    print(f"{name:52s} CIDEr {c:.3f} proxyRUOR* {100*u/n:5.1f} n/img {n/len(cal):.2f} detector-absent {100*miss/n:4.1f}% changed {sum(tok(g[i])!=tok(row[i]['draft']) for i in cal)/len(cal)*100:4.1f}% repaired {tr[2]}/{tr[1]} lost {tr[4]}/{tr[3]}")
    return per
if __name__ == "__main__":
    print("*non-person claims only;", len(cal), "images")
    score({i: row[i]["draft"] for i in cal}, "draft")
    score(system(s4, "today"), "S4 detect + today's correction")
    score(system(lambda f: s4(f) and dis(f), "today"), "LCR-A gate + today's correction")
    score(system(dis, "today"), "LCR-A+ gate + today's correction")
    score(system(s4, "oracle"), "S4 detect + perfect correction")
    score(system(proxy, "today"), "perfect (proxy) detect + today's correction")
    score(system(proxy, "oracle"), "perfect (proxy) detect + perfect correction")
    score(system(lambda f: proxy(f) and dis(f), "oracle"), "perfect detect, limited to P<.5 + perfect corr.")
    score(bplus["real"], "B0+ trained pathway (no evidence)")
    # human ceiling: one reference scored against the other four, beside the draft scored against the same four
    h = d = hn = dn = 0; hc = []; dc = []
    for k in range(5):
        g4 = {i: [tok(x) for j, x in enumerate(refs(i)) if j != k] for i in cal}
        hc.append(Cider().compute_score(g4, {i: [tok(refs(i)[k])] for i in cal})[0]); dc.append(Cider().compute_score(g4, {i: [tok(row[i]["draft"])] for i in cal})[0])
        for i in cal:
            pr = claims.reference_classes([x for j, x in enumerate(refs(i)) if j != k])
            for t, tt in ((0, refs(i)[k]), (1, row[i]["draft"])):
                z = [x for x in claims.extract(tt) if x.kind != "person"]; u = sum(x.cls not in pr for x in z)
                if t: d += u; dn += len(z)
                else: h += u; hn += len(z)
    print(f"4-ref proxy: HUMAN captions unsupported {100*h/hn:.1f}% (n/img {hn/5/len(cal):.2f}, CIDEr {np.mean(hc):.3f}) | DRAFT {100*d/dn:.1f}% (n/img {dn/5/len(cal):.2f}, CIDEr {np.mean(dc):.3f})")
