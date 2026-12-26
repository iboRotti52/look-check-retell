"""Real LCR-G / LCR-A outputs on B_cal, plus one CPU-derivable rule: S4 stuff contradictions never act.
Images whose contradicted claims are all stuff go back to the draft; mixed images are left as LCR-G made them."""
from ceilings import *
E_ = {s: J(f"retell_eval_B_cal_{s}.json")["captions"] for s in ("LCR-G", "LCR-G_norecheck", "LCR-A", "LCR-Aplus")}
only = {i for i in cal if (b := [f for f in F.get(i, []) if s4(f)]) and all(f["kind"] == "stuff" for f in b)}
print("images whose S4 contradictions are only stuff:", len(only), "| all with a contradiction:", sum(any(map(s4, F.get(i, []))) for i in cal))
score({i: row[i]["draft"] for i in cal}, "draft")
for s, g in E_.items():
    score(g, s); score({i: row[i]["draft"] if i in only else g[i] for i in cal}, s + " + stuff exempt")
g, d = E_["LCR-G_norecheck"], {i: row[i]["draft"] for i in cal}
new = [(i, c.cls, c.kind) for i in cal if tok(g[i]) != tok(d[i]) for c in claims.extract(g[i]) if c.kind != "person" and c.cls not in {x.cls for x in claims.extract(d[i])}]
print("new non-person claims written by regeneration:", len(new), "unsupported by refs:", sum(c not in count[i] for i, c, _ in new), "below detector tau:", sum(X[at[i], IX[c]] < tau[IX[c]] for i, c, _ in new))
json.dump([dict(id=i, draft=d[i], new=g[i], accepted=E_["LCR-G"][i] == g[i], bad=[f["cls"] for f in F[i] if s4(f)]) for i in cal if tok(g[i]) != tok(d[i])], open(H / "regen_cases.json", "w"), indent=0)
