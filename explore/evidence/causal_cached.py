"""Is the word's probability tied to the attended region? Reuses the 500-image E2 interventions cached in look_e2. Exploratory."""
from common import *
from signals import F, y, cal, centre
from lcr.vocab import CLASS_INDEX
rows = load("A_B_lcr4.json"); l2 = {r["id"]: r for r in load("A_B_look2.json")}
at = {(rows[int(r)]["id"], int(k)): i for i, (r, k) in enumerate(zip(F["ri"], F["k"]))}
d = json.loads((ROOT / "data/cache/look_e2/progress.json").read_text())
J, D = [], []
for g, c in zip(d["diagnostics"], d["causal"]):
    cl = l2[g["iid"]]["claims"][g["ci"]]
    assert cl["word"] == g["word"] and g["iid"] == c["iid"]
    i = at.get((g["iid"], CLASS_INDEX[cl["cls"]]))
    if i is not None:
        J.append(i); D.append([c["drop_look"], c["drop_random"], c["drop_detector"], c["logp_base"], c["look_tokens"] / 576, c["detector_tokens"] / 576])
J, D = np.array(J), np.array(D)
print("matched non-person claims", len(J), "lp agrees with capsig:", np.corrcoef(D[:, 3], F["cap_lp"][J])[0, 1])
Y, ri = y[J], F["ri"][J]
per_area = lambda x, a: x / np.sqrt(np.maximum(a, 1 / 576))
S = dict(lp=D[:, 3], drop_look=D[:, 0], drop_rand=D[:, 1], look_minus_rand=D[:, 0] - D[:, 1], look_share=(D[:, 0] - D[:, 1]) / (np.abs(D[:, 0]) + np.abs(D[:, 1]) + .1),
         drop_det=D[:, 2], look_per_area=per_area(D[:, 0] - D[:, 1], D[:, 4]), lp_masked_look=D[:, 3] - D[:, 0], lp_masked_rand=D[:, 3] - D[:, 1])
m, v = F["margin"][J], F["vqa_word"][J]
Up, Un = ~Y & (m > 1) & (v > .9), ~Y & ((m < 0) | (v < .5))
print("mentioned", Y.sum(), "U+", Up.sum(), "U-(either)", Un.sum())
for n, s in S.items():
    A = boot(lambda w: auc(s, Y, w), ri, 500); a = Y | Up; b = Up | Un
    print(f"{n:16s} mention {fmt(A)}  M vs U+ {fmt(boot(lambda w: auc(s[a], Y[a], w), ri[a], 500))}  U+ vs U- {fmt(boot(lambda w: auc(s[b], Up[b], w), ri[b], 500))}")
for nm, sel in (("thing", F["stuff"][J] == 0), ("stuff", F["stuff"][J] > 0)):
    s = S["look_minus_rand"]; q = sel & (Up | Un); print(nm, "look_minus_rand U+ vs U-", q.sum(), fmt(boot(lambda w: auc(s[q], Up[q], w), ri[q], 500)))
