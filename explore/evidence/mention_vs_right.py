"""Does captioner confidence / the LCR-A arbiter track being MENTIONED or being RIGHT? Several truth proxies, class control. Exploratory."""
from common import *
from signals import F, y, cal, centre
from lcr import trust
from scipy.optimize import minimize
m, v, ri = F["margin"], F["vqa_word"], F["ri"]
model = json.loads((ROOT / "results/retell_trust.json").read_text())
Xt = np.c_[m, F["cap_lp"], F["cap_vis_gain"], F["cap_entropy"]]
F["p_lcrA"] = np.array([trust.p_supported(model, x) for x in Xt])
C3 = Xt[:, 1:]; f3 = trust.fit(C3[~cal], y[~cal]); F["conf3"] = np.array([trust.p_supported(f3, x) for x in C3])
print("LCR-A B_cal AUROC", auc(F["p_lcrA"][cal], y[cal]), "conf only", auc(F["conf3"][cal], y[cal]))
w = np.array(model["w"][1:]) / model["sd"]; print("raw-scale weights margin, lp, vis_gain, entropy:", w.round(3))
con = np.isin(F["action"], [2, 3])
T = {"detector (m>1 vs m<0)": (m > 1, m < 0), "VQA (>.9 vs <.5)": (v > .9, v < .5), "both": ((m > 1) & (v > .9), (m < 0) & (v < .5)),
     "ITM quartiles": (F["itm_full"] > np.quantile(F["itm_full"], .75), F["itm_full"] < np.quantile(F["itm_full"], .25))}
names = ["conf3", "p_lcrA", "cap_lp", "cap_lp_null", "cap_vis_gain", "cons"]
for t, (yes, no) in T.items():
    for lab, sel in (("all B", np.ones(len(y), bool)), ("things", F["stuff"] == 0)):
        Up, Un, Mt = ~y & yes & sel, ~y & no & sel, y & yes & sel
        print(f"\n== truth proxy {t}, {lab}: M+ {Mt.sum()} U+ {Up.sum()} U- {Un.sum()}")
        for n in names:
            s = F[n]; sc = centre(s, F["k"], np.ones(len(y), bool)); a, b = Mt | Up, Up | Un
            print(f"  {n:13s} MENTION {fmt(boot(lambda w: auc(s[a], y[a], w), ri[a], 300))}  RIGHT {fmt(boot(lambda w: auc(s[b], Up[b], w), ri[b], 300))}  RIGHT within class {fmt(boot(lambda w: auc(sc[b], Up[b], w), ri[b], 300))}")
print("\n== inside S4's contradictions (the claims LCR-A decides on); truth proxy = VQA")
for lab, s0 in (("all B", con), ("B_cal", con & cal)):
    print(lab, "contradicted", s0.sum(), "unmentioned", (~y[s0]).mean().round(3), "VQA<.5", (v[s0] < .5).mean().round(3))
    for n in ["conf3", "p_lcrA", "margin", "cap_vis_gain", "agree_excess", "R1"]:
        a = s0; b = s0 & ((v > .9) | (v < .5))
        print(f"  {n:13s} mentioned {fmt(boot(lambda w: auc(F[n][a], y[a], w), ri[a], 300))}   VQA present {fmt(boot(lambda w: auc(F[n][b], v[b] > .9, w), ri[b], 300))}  n={b.sum()}")
    act = s0 & (F["p_lcrA"] < .5); hold = s0 & (F["p_lcrA"] >= .5)
    print("  LCR-A acts", act.sum(), "holds", hold.sum(), "| VQA<.5: acted", (v[act] < .5).mean().round(3), "held", (v[hold] < .5).mean().round(3), "| unmentioned: acted", (~y[act]).mean().round(3), "held", (~y[hold]).mean().round(3))
plus = ~con & (F["p_lcrA"] < .5); print("LCR-A+ extra claims (S4 kept):", plus.sum(), "of which cal", (plus & cal).sum(), "| detector m>1:", (m[plus] > 1).mean().round(3), "VQA>.9:", (v[plus] > .9).mean().round(3), "VQA<.5", (v[plus] < .5).mean().round(3), "stuff", F["stuff"][plus].mean().round(3))
