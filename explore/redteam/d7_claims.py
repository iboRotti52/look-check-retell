"""(a) untrained rewrite on dev, same gate and filter; (b) LCR against cut where both edit; (c) U if a removal only counts as good when the blind AI judge marked that word."""
import sys; sys.path[:0] = [".", "scripts", "explore/combined", "explore/redteam"]
import json, csv, collections, numpy as np, dev as V, d1_recompute as D
from compare import cascade
J = D.J; q = lambda x, s=1: (x.mean().round(2), np.quantile(np.random.default_rng(s).multinomial(len(x), np.ones(len(x)) / len(x), size=3000) @ x / len(x), [.025, .975]).round(2))
U = lambda A: 100 * (A[:, 0] - A[:, 1] - A[:, 2] + A[:, 3])
E = J("explore/combined/dev_edits.json"); tx = {}; [tx.update(V.texts_for(s)) for s in V.SPLITS]; dr = {r["id"]: r["draft"] for s in V.SPLITS for r in J(D.P + f"A_{s}_lcr4.json")}
print("(a) BLIP dev, final cascade"); R = {}
for n, k in (("plus_look (LCR)", "plus_look"), ("plus_ctrl", "plus_ctrl"), ("re_look, untrained", "re_look"), ("re_ctrl", "re_ctrl"), ("cemplus, no crop", "cemplus_prefix"), ("cemplus, no evidence", "cemplus_none"), ("cut", "cut")):
    R[n] = D.show(n, D.stat(dr | {e["id"]: cascade(e["draft"], e["cls"], tx[e["id"], e["cls"]], (k, "cut")) for e in E}, dr))
for n in R: print("   LCR minus", n, *q(R["plus_look (LCR)"] - R[n]))
G = J(D.P + "lcr_external_git_captions.json"); d = G["drafts"]; b = {i for i in d if G["LCR"][i] != d[i] and G["LCR@cut"][i] != d[i]}
print("(b) GIT, images both edit"); D.show("LCR", D.stat(G["LCR"], d, keep=lambda i: i in b)); D.show("cut", D.stat(G["LCR@cut"], d, keep=lambda i: i in b)); D.show("LCR, where cut cannot", D.stat(G["LCR"], d, keep=lambda i: G["LCR"][i] != d[i] and i not in b))
names = collections.defaultdict(set)
for f, c in D.node.items(): names[c] |= set(f.split())
print("(c) removals re-scored with the judge's marks")
for rnd, ref, N in (("lcr2", "B0", 5000), ("git", "GIT", 2000)):
    K = J(f"output/judge/{rnd}/key.json"); T = {t["item"]: t["captions"] for t in J(f"output/judge/{rnd}/items.json")}; L = {(x["item"].zfill(3), x["caption"]): x for x in csv.DictReader(open(f"output/judge/{rnd}/labels_AI.csv"))}
    for part in (("all",) if rnd == "git" else ("all", "cocodev")):
        r = []; n = N if part == "all" else 2000; mark = [0, 0, 0]
        for x in K["key"]:
            if "LCR" not in x["sample"] or (part != "all" and not x["id"].startswith(part)): continue
            a, o = (x["shown"][s] for s in (ref, "LCR")); ta, to = (T[x["item"]]["abc".index(v)] for v in (a, o)); wa = L[x["item"], a]["wrong_words"].split(); tr = D.TR[x["id"]]
            A, O = set(D.ment(ta)), set(D.ment(to)); out = (A - O) - tr; ok = [any(D.sing(w) in names[c] for w in wa) for c in out]; mark = [mark[0] + len(out), mark[1] + sum(ok), mark[2] + sum(not k and not int(L[x["item"], a]["unsure"]) for k in ok)]
            base = -len((A - O) & tr) - len((O - A) - tr) + len((O - A) & tr); r.append([base + len(out), base + sum(1 if k else -1 for k in ok), base + sum(ok)])
        r = 100 * np.r_[np.array(r, float), np.zeros((n - len(r), 3))]
        print(rnd, part, "COCO-wrong removals", mark[0], "judge marked", mark[1], "not marked and sure", mark[2], "| U COCO", *q(r[:, 0]), "| unmarked = correct word lost", *q(r[:, 1]), "| unmarked = no credit", *q(r[:, 2]))
