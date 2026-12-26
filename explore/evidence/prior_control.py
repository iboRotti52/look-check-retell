"""Is the name memory reading the region, or only knowing that some names are common? Exploratory."""
from memory import *
B = np.where(bank)[0]; pr = np.bincount(k[B], minlength=len(CLASSES)).astype(float)
own = pr[k]; riv = np.array([pr[M[c]].sum() for c in k]); F["freq"] = np.log((own + .5) / (riv + .5)); F["mem_minus_freq"] = F["mem_best"] - F["freq"]; F["look_minus_freq"] = F["mem_look"] - F["freq"]
rng = np.random.default_rng(0); perm = rng.permutation(len(k))
sb, _ = vote(E["best"][perm], bank); F["mem_shuffled"] = sb
a = confirmed | disputed; allb = np.ones(len(k), bool)
for n in ("freq", "mem_shuffled", "mem_best", "mem_look", "mem_minus_freq", "look_minus_freq", "margin", "cap_lp"):
    s, sc = F[n], centre(F[n], k, allb)
    print(f"{n:16s} raw {fmt(boot(lambda w: auc(s[a], confirmed[a], w), ri[a], 500))}  within class {fmt(boot(lambda w: auc(sc[a], confirmed[a], w), ri[a], 500))}")
# matched pairs: every disputed claim against confirmed claims of the SAME class only (no shrinkage, no class information left)
def matched(s, w):
    num = den = 0.
    for c in np.unique(k[disputed]):
        d, p = np.where(disputed & (k == c))[0], np.where(confirmed & (k == c))[0]
        if len(p): W = np.outer(w[d], w[p]); num += (W * ((s[p][None] > s[d][:, None]) + .5 * (s[p][None] == s[d][:, None]))).sum(); den += W.sum()
    return num / den if den else np.nan
print("\nsame-class pairs only (chance 0.5; frequency carries nothing here)")
for n in ("freq", "mem_shuffled", "mem_best", "mem_look", "margin", "R", "cap_lp", "cap_lp_null", "cap_vis_gain", "cons", "vqa_word"): print(f"  {n:13s} {fmt(boot(lambda w: matched(F[n], w), ri, 500))}")
print("  mem_best - cap_lp", fmt(boot(lambda w: matched(F["mem_best"], w) - matched(F["cap_lp"], w), ri, 500)), "| mem_best - margin", fmt(boot(lambda w: matched(F["mem_best"], w) - matched(F["margin"], w), ri, 500)), "| mem_look - margin", fmt(boot(lambda w: matched(F["mem_look"], w) - matched(F["margin"], w), ri, 500)))
def matched_om(s, w, pos, neg):
    num = den = 0.
    for c in np.unique(k[neg]):
        d, p = np.where(neg & (k == c))[0], np.where(pos & (k == c))[0]
        if len(p): W = np.outer(w[d], w[p]); num += (W * ((s[p][None] > s[d][:, None]) + .5 * (s[p][None] == s[d][:, None]))).sum(); den += W.sum()
    return num / den if den else np.nan
pres = (m > 1) & (v > .9); gone = ~y & ((m < 0) | (v < .5))
print("\nsame-class pairs: MENTION = named vs unnamed, both verifiers say present; RIGHT = unnamed present vs unnamed with a verifier saying absent", (pres & y).sum(), (pres & ~y).sum(), gone.sum())
for n in ("cap_lp", "cap_lp_null", "cap_vis_gain", "cons", "mem_best", "scene_det"): print(f"  {n:13s} MENTION {fmt(boot(lambda w: matched_om(F[n], w, pres & y, pres & ~y), ri, 200))}  RIGHT {fmt(boot(lambda w: matched_om(F[n], w, pres & ~y, gone), ri, 200))}")
