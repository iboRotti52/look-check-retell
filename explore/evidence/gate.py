"""Which second witness should S4's own instructions need before Retell acts? No threshold is fitted here except LCR-A's own.
Also: the general-class fallback, conformal control of wrongly touched claims, paired comparisons. Exploratory."""
from rename import *
from arbiter import Po
pA, n1 = Po["LCR-A (now)"], np.ones(len(k), bool); mem = np.maximum(o_l, o_b) > 0
rep, rem, thing = act == 2, act == 3, F["stuff"] == 0; g = inref(s4sub)
def split(name, base, keep, good, bad):
    f = lambda w: [(w * (base & keep)).sum()] + [x for lab in (good, bad) for x in ((w * (base & keep & lab)).sum() / max((w * (base & keep)).sum(), 1e-9), (w * (base & keep & lab)).sum() / max((w * (base & keep)).sum(), 1e-9) - (w * (base & ~keep & lab)).sum() / max((w * (base & ~keep)).sum(), 1e-9))]
    p, lo, hi = boot(f, ri, 1000)
    print(f"  {name:36s} acts {int(p[0]):3d}/{base.sum()} | good {p[1]:.2f} (acts-holds {p[2]:+.2f}[{lo[2]:+.2f},{hi[2]:+.2f}]) | harm {p[3]:.2f} (acts-holds {p[4]:+.2f}[{lo[4]:+.2f},{hi[4]:+.2f}])")
for lab, part in (("all B", n1), ("B_cal", cal)):
    print(f"\nREPLACE {lab}: good = substitute in refs and old name not; harm = old name in refs")
    b_ = rep & part; good = g & ~anyref
    for n, s in (("memory, either box > 0", mem), ("memory, Look box > 0", o_l > 0), ("memory, claim's best box > 0", o_b > 0), ("LCR-A P<.5 (out of fold)", pA < .5), ("VQA of claim < .9", v < .9), ("memory OR... LCR-A and memory", mem & (pA < .5))): split(n, b_, s, good, anyref)
    print(f"REMOVE {lab}: harm = the removed word is in the references (certain harm); good = VQA<.5 (a weak proxy)")
    for kd, q in (("thing", thing), ("stuff", ~thing)):
        for n, s in (("LCR-A P<.5 (out of fold)", pA < .5), ("VQA < .9", v < .9), ("no name support (mem share<0)", F["mem_best_share"] < 0), ("scene_det < 0", F["scene_det"] < 0), ("scene_det<0 and VQA<.9", (F["scene_det"] < 0) & (v < .9))): split(kd + ": " + n, rem & part & q, s, v < .5, anyref)
print("\nGENERAL CLASS: share of images whose references name ANY class of the claim's group (includes the claimed one)")
GR = np.array([re_.GROUP[c] for c in CLASSES]); grp = np.array([(CNT[r][GR == GR[c]] > 0).any() for r, c in zip(ri, k)]); other = np.array([(CNT[r][(GR == GR[c]) & (np.arange(len(CLASSES)) != c)] > 0).any() for r, c in zip(ri, k)])
rng = np.random.default_rng(0); rp = rng.permutation(len(CNT)); chance = np.array([(CNT[rp[r]][GR == GR[c]] > 0).any() for r, c in zip(ri, k)])
for n, q in (("replace", rep), ("remove thing", rem & thing), ("remove stuff", rem & ~thing)): print(f"  {n:13s} n={q.sum()} claimed class {anyref[q].mean():.2f}  group {fmt(boot(lambda w: (w*(q&grp)).sum()/(w*q).sum(), ri, 500))}  same group in a random image {chance[q].mean():.2f}")
from collections import Counter; print("  remove-thing groups:", {a: (n, round(grp[rem & thing & (GR[k] == a)].mean(), 2)) for a, n in Counter(GR[k[rem & thing]]).most_common()})
print("\nCONFORMAL: touch when P(supported) is below the alpha-quantile of confirmed claims (>=1 reference) in held-out B_fit; realised on B_cal")
from lcr import trust
fit, hold = ~cal & (fold_ := np.random.default_rng(1).integers(0, 5, ri.max() + 1)[ri]) < 3, None
fit = ~cal & (fold_ < 3); hold = ~cal & (fold_ >= 3)
for n, fs in (("margin", ["margin"]), ("LCR-A", ["margin", "cap_lp", "cap_vis_gain", "cap_entropy"]), ("margin+R+memory", ["margin", "R", "mem_best", "mem_look"])):
    X = np.c_[tuple(F[f] for f in fs)].astype(float); f = trust.fit(X[fit], y[fit]); p = np.array([trust.p_supported(f, x) for x in X])
    for a in (.02, .05, .1):
        t = np.sort(p[hold & anyref]); t = t[max(int(np.floor(a * (len(t) + 1))) - 1, 0)]
        q = p <= t; r = boot(lambda w: [(w * (q & cal & anyref)).sum() / (w * (cal & anyref)).sum(), (w * (q & cal & ~anyref)).sum() / (w * (cal & ~anyref)).sum(), (w * (q & cal & anyref)).sum() / max((w * (q & cal)).sum(), 1e-9)], ri, 500)
        print(f"  {n:16s} alpha {a:.2f}: confirmed touched, unmentioned touched, share of touched that were confirmed  {fmt(r)}")
print("\nPaired AUROC on the 51 disputes, all B: memory (best box) minus captioner lp; memory (Look box) minus lp; within class")
a = confirmed | disputed; all_ = np.ones(len(k), bool)
C_ = {n: centre(F[n], k, all_) for n in ("mem_best", "mem_look", "cap_lp")}
for S_, nm in ((F, "raw"), (C_, "within class")):
    print(" ", nm, fmt(boot(lambda w: [auc(S_[n][a], confirmed[a], w) - auc(S_["cap_lp"][a], confirmed[a], w) for n in ("mem_best", "mem_look")], ri[a], 1000)))
