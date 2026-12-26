"""Which signals say 'it is really there' once being mentioned is held fixed? Only UNMENTIONED claims, truth read by the VQA
model (never used by S4, by any signal here, or by the references): present > .9, absent < .5. Exploratory."""
from memory import *
from sklearn.linear_model import LogisticRegression
u = ~y & ((v > .9) | (v < .5)); t = v > .9; pres_y = y & t & (m > 1); pres_n = ~y & t & (m > 1)
def matched(s, w, pos, neg):
    num = den = 0.
    for c in np.unique(k[neg]):
        d, p = np.where(neg & (k == c))[0], np.where(pos & (k == c))[0]
        if len(p): W = np.outer(w[d], w[p]); num += (W * ((s[p][None] > s[d][:, None]) + .5 * (s[p][None] == s[d][:, None]))).sum(); den += W.sum()
    return num / den if den else np.nan
print("unmentioned: present", (u & t).sum(), "absent", (u & ~t).sum())
print(f"{'':16s}RIGHT (unmentioned, VQA) raw | same class | MENTION same class")
for n in ("margin", "R", "rank1", "cap_lp", "cap_lp_null", "cap_vis_gain", "cap_entropy", "cons", "mem_best", "mem_look", "scene_det", "scene_mention", "agree_excess", "agree_soft"):
    s = F[n] * (-1 if n in ("rank1", "cap_entropy") else 1)
    print(f"  {n:14s}{fmt(boot(lambda w: auc(s[u], t[u], w), ri[u], 300))}  {fmt(boot(lambda w: matched(s, w, u & t, u & ~t), ri, 300))}  {fmt(boot(lambda w: matched(s, w, pres_y, pres_n), ri, 100))}")
fold = np.random.default_rng(415).integers(0, 5, ri.max() + 1)[ri]; P_ = {}
cap3 = ["cap_lp", "cap_vis_gain", "cap_entropy"]
for n, fs in {"margin": ["margin"], "margin+R": ["margin", "R"], "margin+R+captioner": ["margin", "R"] + cap3, "margin+R+scene+memory": ["margin", "R", "scene_det", "mem_best", "mem_look"], "margin+R+scene": ["margin", "R", "scene_det"], "everything": ["margin", "R", "scene_det", "mem_best", "mem_look"] + cap3}.items():
    X = np.c_[tuple(F[f] for f in fs)].astype(float); o = np.full(len(k), np.nan)
    for g in range(5):
        tr, te = u & (fold != g), u & (fold == g); mu, sd = X[tr].mean(0), X[tr].std(0)
        o[te] = LogisticRegression(C=1., class_weight="balanced").fit((X[tr] - mu) / sd, t[tr]).decision_function((X[te] - mu) / sd)
    P_[n] = o
print("\nlogistic fitted to VQA truth on unmentioned claims, out of fold: AUROC and gain over margin+R")
for n, o in P_.items(): print(f"  {n:24s}{fmt(boot(lambda w: [auc(o[u], t[u], w), auc(o[u], t[u], w) - auc(P_['margin+R'][u], t[u], w)], ri[u], 500))}")
