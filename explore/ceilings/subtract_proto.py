"""Prototype of 'Retell may only subtract': a correction may not bring in a noun the draft did not have, except S4's
substitute. Uses real LCR-G proposals + rule edits + the blind labels. POST HOC: the rule was thought of after reading
these 49 cases, so this is a hypothesis, not a test."""
import contextlib, io as _io
with contextlib.redirect_stdout(_io.StringIO()):
    from ab_score import *
def nouns(t): return {claims._lemma(w) for w, g in nltk.pos_tag(claims.words(t)) if g[:2] == "NN"}
def adds(n, which):
    k = key[n]; bad = [f for f in F[k["id"]] if s4(f)]; ok_ = nouns(k["shown"][k["draft"]]) | {f["sub"] for f in bad}
    return nouns(k["shown"][k[which]]) - ok_
gates = {"S4": lambda f: True, "P<.5": dis, "non-stuff": lambda f: f["kind"] != "stuff", "P<.5 non-stuff": lambda f: dis(f) and f["kind"] != "stuff",
         "P<.5 non-stuff, remove only": lambda f: dis(f) and f["kind"] != "stuff" and f["act"] == "remove"}
D = [val(n, "draft") for n in range(len(key))]
print("regen proposals that add a noun:", sum(bool(adds(n, "regen")) for n in range(len(key))), "/", len(key))
for g, gate in gates.items():
    T = {n for n in range(len(key)) if all(gate(f) for f in F[key[n]["id"]] if s4(f))}
    rec_ok = {n: tok(G[key[n]["id"]]) == key[n]["shown"][key[n]["regen"]] for n in T}
    for s, ch in (("LCR-G as is", lambda n: "regen" if rec_ok[n] else "draft"), ("regen, no new noun", lambda n: "regen" if not adds(n, "regen") else "draft"),
                  ("rule edit", lambda n: "edit"), ("no-new-noun regen, else rule edit", lambda n: "regen" if not adds(n, "regen") else "edit")):
        v = [val(n, ch(n)) if n in T else D[n] for n in range(len(key))]
        print(f"{g:28s} {s:36s} acts {len(T):2d} wrong {sum(x[0] for x in D)} -> {sum(x[0] for x in v):2d} better {sum(x[0]<y[0] for x,y in zip(v,D))} worse {sum(x[0]>y[0] for x,y in zip(v,D))} broken {sum(x[1] for x in v)}")
