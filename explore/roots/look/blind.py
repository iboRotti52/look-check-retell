"""k: 36 wrong words whose names differ between Look and its rivals, as blind sheets; and the rule for candidate e.

    python explore/roots/look/blind.py make      # sheets without any name or box; the key is written, not printed
    python explore/roots/look/blind.py score     # reads meant_labels.json {"1": "dog", "2": "none", ...}; a list = any of these
    python explore/roots/look/blind.py rule      # candidate e, automatic rule on the beam drafts + sheets
"""
from sheet import *

KEY = Path(__file__).parent / "meant_key.json"
if __name__ == "__main__" and sys.argv[1] == "make":
    import meant as M
    A, rng = ("look", "look_eye", "look_kin", "look_eye_kin", "det", "eye", "eye_kin", "elsewhere"), np.random.default_rng(2028); S = [t for t in M.W if t["p"] < .5 and len({t["names"][a] for a in ("look", "det", "eye", "eye_kin")}) > 1]; seen, pick = set(), []
    for k in rng.permutation(len(S)):
        t = S[k]
        if t["id"] not in seen and len(pick) < 36:
            seen.add(t["id"]); pick.append(dict(id=t["id"], src=t["src"], word=t["word"], o=t["o"], draft=M.D[t["src"], t["id"]]["draft"], names={a: t["names"][a] for a in A}))
    cache.save_json(dict(eligible=len(S), items=pick), KEY); sheets("blind", [dict(id=x["id"], title=f"[{x['word']}] | {x['draft']}") for x in pick])
elif __name__ == "__main__" and sys.argv[1] == "score":
    K, J = cache.load_json(KEY)["items"], cache.load_json(Path(__file__).parent / "meant_labels.json"); L = [(x, [J[str(n + 1)]] if isinstance(J[str(n + 1)], str) else J[str(n + 1)]) for n, x in enumerate(K)]; S = [(x, j) for x, j in L if j != ["none"]]; h = {a: np.array([x["names"][a] in j for x, j in S], float) for a in K[0]["names"]}; rng = np.random.default_rng(415); b = rng.integers(0, len(S), (4000, len(S)))
    R = dict(read=len(L), means_a_COCO_thing=len(S), right={a: int(v.sum()) for a, v in h.items()}, gaps={f"look - {a}": [round(float((h["look"] - h[a]).mean()), 3), *np.quantile((h["look"] - h[a])[b].mean(1), [.025, .975]).round(3).tolist()] for a in ("det", "eye", "eye_kin", "elsewhere")} | {"look_eye - eye": [round(float((h["look_eye"] - h["eye"]).mean()), 3), *np.quantile((h["look_eye"] - h["eye"])[b].mean(1), [.025, .975]).round(3).tolist()]}); print(R); cache.save_json(R, Path(__file__).parent / "meant_read.json"); [print(n + 1, x["word"], j, x["names"]) for n, (x, j) in enumerate(L)]
elif __name__ == "__main__":
    T, D, sup = table(); out, tot = [], collections.Counter()
    for src in SRC:
        for t in T:
            if t["src"] != src or not t["reg"] or t["p"] < .5:
                continue
            d = D[src, t["id"]]; ban = set(metric.mentions(d["draft"])) | {"orange", "background"}; q = max((k for k in t["at3"] if k not in ban), key=t["at3"].get)
            if t["at3"][q] > .3 and t["at3"][t["o"]] < t["at3"][q] / 3 and d["eye"].get(q, 0) >= .5:
                tot[src, "sibling" if sup.get(q) == t["sup"] else "foreign"] += 1; src == "beam" and out.append(dict(id=t["id"], word=t["word"], o=t["o"], name=q, sib=sup.get(q) == t["sup"], draft=d["draft"], look=t["reg"][0][0], right=t["right"]))
    print(dict(tot), "of words", {s: sum(t["src"] == s and t["p"] >= .5 for t in T) for s in SRC}); cache.save_json(dict(counts={" ".join(k): v for k, v in tot.items()}, beam=out), Path(__file__).parent / "rule_e.json"); [print(n + 1, x["id"], x["word"], "->", x["name"], "sibling" if x["sib"] else "", "" if x["right"] else "CHAIR-wrong", "|", x["draft"]) for n, x in enumerate(out)]
    sheets("rule", [dict(id=x["id"], title=f"[{x['word']}] -> {x['name']} | {x['draft']}", look=[x["look"]]) for x in out if x["sib"]])
