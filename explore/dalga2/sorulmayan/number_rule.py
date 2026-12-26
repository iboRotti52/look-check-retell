"""Number repair: word eye proposes, matcher confirms. python number_rule.py check | propose | sheets. CPU (itm.py in between)."""
import sys
from plural import *
from plural import N, W
import lcr_rows as R, spelling
NUM = {"a": 0, "two": 1, "three": 2, "several": 3}; LEX = spelling.lexicon()
def edits(i, t):
    """[(odds, new caption)] where the word eye finds another number likelier"""
    E = eyes(i); w = lambda x: float(E.w[i][E.at[x]]) if x in E.at else 0.; out = []
    for o, ph, d in odds(i, t):
        if o <= 0 or " + " in ph: continue
        b = 0 if d == "down" else max((1, 2, 3) if d == "up" else (2, 3), key=lambda b: w(N.WORD[b])); s = N.renumber(t, ph, b)
        if s and s != t and spelling.broken(s, LEX) is None: out.append((o, s))
    return sorted(out, reverse=True)[:1]
if __name__ == "__main__":
    setup([Eyes(f"cocofit{k}") for k in range(3)])
    if sys.argv[1] == "check":
        E = ROOT / "explore/roots/eylem_sayi"; seen = {}
        for a, b in (("number_judge_key", "number_judged"), ("number_judge_up_key", "number_judged_up")):
            Y = L(E / f"{b}.json")
            for n, t in enumerate(L(E / f"{a}.json")):
                v = Y[str(n + 1)]; w = 0 if v == "=" else 1 if (v == "A") == bool(t["flip"]) else -1; o = [x[0] for x in odds(t["image"], norm(t["old"])) if x[1] == t["stated"][2]]; seen.setdefault(t["image"], (w, Z[t["image"]][t["new"]] - Z[t["image"]][t["old"]], o[0] if o else None))
        q = list(seen.values()); c = lambda f: (sum(w > 0 for w, m, o in q if f(m, o)), sum(w < 0 for w, m, o in q if f(m, o))); print("one edit per picture", len(q), "all", c(lambda m, o: True), "matcher > 0", c(lambda m, o: m > 0), "matcher <= 0", c(lambda m, o: m <= 0), "| word eye > 0", c(lambda m, o: o is not None and o > 0), "word eye <= 0", c(lambda m, o: o is not None and o <= 0), "| both > 0", c(lambda m, o: o is not None and o > 0 and m > 0))
    else:
        used = {k["id"] for k in L(J / "all_random/key.json")["items"]}; T = {}; n = 0
        for s in ("cocodev0", "cocodev1"):
            for i, t in R.rows(s)["system"].items():
                n += 1; e = edits(i, norm(t))
                if e and i not in used: T[i] = (norm(t), e[0][1])
        if sys.argv[1] == "propose": cache.save_json([[(i, x) for i, v in T.items() for x in v]], HERE / "tmp/jobs.json"); print(n, "captions,", len(T), "proposals")
        else:
            G = {f"cocodev|{i}": dict(LCR=a, number=b) for i, (a, b) in T.items() if a in Z.get(i, {}) and b in Z[i] and Z[i][b] > Z[i][a]}; cache.save_json(G, HERE / "tmp/number_texts.json"); print(len(T), "proposals,", sum(a in Z.get(i, {}) and b in Z[i] for i, (a, b) in T.items()), "read,", len(G), "confirmed"); cache.save_json({f"cocodev|{i}": dict(LCR=a, number=b) for i, (a, b) in T.items()}, HERE / "tmp/number_all.json"); [print("confirmed" if f"cocodev|{i}" in G else "rejected ", a, "=>", b) for i, (a, b) in list(T.items())[:26]]

