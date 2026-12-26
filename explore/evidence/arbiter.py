"""Compare arbiters: fitted on B_fit, tested on B_cal; name-dispute label and VQA read out-of-fold over all of B. Exploratory."""
from common import *
from signals import F, y, cal
from lcr import trust
ri, k, m, v = F["ri"].astype(int), F["k"].astype(int), F["margin"], F["vqa_word"]
z = np.load(OUT / "mem.npz"); F.update({n: z[n] for n in z.files if n not in ("disputed", "confirmed", "omitted")})
disp, conf, omit = z["disputed"], z["confirmed"], z["omitted"]
fold = np.random.default_rng(415).integers(0, 5, ri.max() + 1)[ri]
A = ["margin", "cap_lp", "cap_vis_gain", "cap_entropy"]
SETS = {"detector margin": ["margin"], "LCR-A (now)": A, "captioner only": A[1:], "blind language prior only": ["cap_lp_null"],
        "margin+memory": ["margin", "mem_best", "mem_look"], "margin+R+memory": ["margin", "R", "mem_best", "mem_look"],
        "margin+R+memory+scene_det": ["margin", "R", "mem_best", "mem_look", "scene_det"], "LCR-A+R": A + ["R"], "LCR-A+memory": A + ["mem_best", "mem_look"],
        "LCR-A+R+memory+scene": A + ["R", "mem_best", "mem_look", "scene_det"], "LCR-A+VQA": A + ["vqa_word", "vqa_ens"],
        "LCR-A+agree": A + ["agree_excess", "agree_iou", "agree_soft", "map_share"], "LCR-A+cons": A + ["cons"],
        "all": A + ["R", "mem_best", "mem_look", "scene_det", "vqa_word", "vqa_ens", "cons"]}
fitp = lambda X, tr, te: (lambda f: 1 / (1 + np.exp(-(f["w"][0] + (X[te] - f["mu"]) / f["sd"] @ np.array(f["w"][1:])))))(trust.fit(X[tr], y[tr]))
Pc, Po = {}, {}
for n, fs in SETS.items():
    X = np.c_[tuple(F[f] for f in fs)].astype(float); Pc[n] = fitp(X, ~cal, cal); o = np.zeros(len(y))
    for g in range(5): o[fold == g] = fitp(X, fold != g, fold == g)
    Po[n] = o
if __name__ == "__main__":
    base = "LCR-A (now)"; con = np.isin(F["action"], [2, 3]); a = conf | disp; u = ~y & ((v > .9) | (v < .5)); d2 = ~y & ((m > 1) | (m < 0))
    mt = (y | ~y) & (m > 1) & (v > .9)
    print("n: cal", cal.sum(), "disputed", disp.sum(), "confirmed", conf.sum(), "contradicted", con.sum())
    for n in SETS:
        l = lambda P, s, lab: fmt(boot(lambda w: [auc(P[s], lab[s], w), auc(P[s], lab[s], w) - auc(Po[base][s], lab[s], w)], ri[s], 300))
        print(f"\n{n}\n   mention label, B_cal: AUROC, gain over LCR-A  {fmt(boot(lambda w: [auc(Pc[n], y[cal], w), auc(Pc[n], y[cal], w) - auc(Pc[base], y[cal], w)], ri[cal], 500))}")
        print(f"   right NAME (51 disputes, OOF)                 {l(Po[n], a, conf)}")
        print(f"   VQA present vs absent, unmentioned claims     {l(Po[n], u, v > .9)}")
        print(f"   salience only (detector+VQA both say present) {l(Po[n], mt, y)}")
        print(f"   inside S4 contradictions: mentioned           {l(Po[n], con, y)}")
