"""Does the detector score AT THE ATTENDED BOXES (R) add to the image-wide score, or is it only undoing tau? Exploratory.
Controls: raw image-wide score X (no tau), and the claim's score at boxes Look chose for ANOTHER word of the same caption."""
from memory import *
from lcr import trust
from sklearn.linear_model import LogisticRegression
owl = mmap_npz(ROOT / "data/cache/owl/train.npz"); rows = load("A_B_lcr4.json"); q = np.load(ROOT / "data/cache/owl" / b["query_file"]).astype(np.float32)
Ro = np.full(len(k), np.nan); rng = np.random.default_rng(0)
for i, (r, c) in enumerate(zip(ri, k)):
    oth = [x["rec_att"]["region_indices"] for x in rows[r]["claims"] if x["cls"] != CLASSES[c] and x["rec_att"]["region_indices"]]
    if not oth: continue
    j = int(rows[r]["id"].rsplit("_", 1)[1]); top = np.asarray(oth[rng.integers(len(oth))])
    lg = (np.array(owl["embeds"][j][top], np.float32) @ q.T + owl["shift"][j][top][:, None]) * owl["scale"][j][top][:, None]
    Ro[i] = re_.rival_matrix(lg, M, b["rival_weight"])[:, c].max()
F["R_other"] = Ro; has = np.isfinite(Ro); u = ~y & has & ((v > .9) | (v < .5)); t = v > .9
F["gap"] = F["X"] - F["R"]
fold = np.random.default_rng(415).integers(0, 5, ri.max() + 1)[ri]
S_ = {"margin": ["margin"], "margin+X": ["margin", "X"], "margin+X+R": ["margin", "X", "R"], "margin+X+R_other": ["margin", "X", "R_other"], "margin+X+R+captioner": ["margin", "X", "R", "cap_lp", "cap_vis_gain", "cap_entropy"], "margin+X+captioner": ["margin", "X", "cap_lp", "cap_vis_gain", "cap_entropy"]}
O, C_ = {}, {}
cs = cal & has
for n, fs in S_.items():
    X = np.c_[tuple(F[f] for f in fs)].astype(float); o = np.full(len(k), np.nan)
    for g in range(5):
        tr, te = u & (fold != g), u & (fold == g); mu, sd = X[tr].mean(0), X[tr].std(0)
        o[te] = LogisticRegression(class_weight="balanced").fit((X[tr] - mu) / sd, t[tr]).decision_function((X[te] - mu) / sd)
    O[n] = o; f = trust.fit(X[~cal & has], y[~cal & has]); C_[n] = np.full(len(k), np.nan); C_[n][cs] = [trust.p_supported(f, x) for x in X[cs]]
print("n unmentioned present/absent", (u & t).sum(), (u & ~t).sum(), "| B_cal", cs.sum())
print("share of claims whose best box image-wide is not among the attended ones:", (F["gap"] > 1e-4).mean().round(3))
for n in S_:
    print(f"  {n:22s} VQA truth, gain over margin+X {fmt(boot(lambda w: [auc(O[n][u], t[u], w), auc(O[n][u], t[u], w) - auc(O['margin+X'][u], t[u], w)], ri[u], 500))} | mention B_cal {fmt(boot(lambda w: [auc(C_[n][cs], y[cs], w), auc(C_[n][cs], y[cs], w) - auc(C_['margin+X'][cs], y[cs], w)], ri[cs], 500))}")
for n in ("X", "R", "R_other", "gap"): print(f"  single {n:8s} VQA truth {fmt(boot(lambda w: auc(F[n][u], t[u], w), ri[u], 300))}")
