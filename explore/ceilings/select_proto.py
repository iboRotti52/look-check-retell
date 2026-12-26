"""Prototype: verify-and-select. Draft kept unless Check distrusts one of its claims; then take the first other caption the
SAME captioner already produced whose claims OWLv2 all supports. Cached pool only: 2 nucleus samples + B0+ caption."""
from ceilings import *
def margins(i, t): return [X[at[i], IX[c.cls]] - tau[IX[c.cls]] for c in claims.extract(t) if c.kind != "person"]
def ok(i, t, m=0.): v = [x for x in margins(i, t) if np.isfinite(x)]; return bool(v) and min(v) >= m
def rank(i, t): return min([x for x in margins(i, t) if np.isfinite(x)], default=-9)
pools = {"2 samples": lambda i: cons[i]["examples"], "B0+": lambda i: [bplus["real"][i]], "B0+ then samples": lambda i: [bplus["real"][i], *cons[i]["examples"]]}
edit = system(s4, "today")
if __name__ == "__main__":
    for tn, trig in (("S4", s4), ("S4&P<.5", lambda f: s4(f) and dis(f)), ("P<.5", dis)):
        T = [i for i in cal if any(trig(f) for f in F.get(i, []))]
        for pn, pool in pools.items():
            g = {i: row[i]["draft"] for i in cal}; hit = 0; new = nw = kept = 0
            for i in T:
                bad = {f["cls"] for f in F[i] if trig(f)}
                c = [t for t in pool(i) if ok(i, t) and not bad & {x.cls for x in claims.extract(t)}]
                if c: g[i] = c[0]; hit += 1
            score(g, f"{tn} -> {pn}: trig {len(T)} accepted {hit}")
