"""Univariate signals and the 'mentioned vs right' decomposition on B_cal. Exploratory.

    OMP_NUM_THREADS=2 LCR_DEVICE=cpu .venv/bin/python explore/evidence/signals.py
"""
from common import *
z = np.load(OUT / "feats.npz"); F = {k: z[k] for k in z.files if z[k].shape == z["ri"].shape}
ok = (F["action"] != 4) & np.isfinite(F["tau"]) & np.isfinite(F["cap_lp"]) & np.isfinite(F["vqa_word"]) & np.isfinite(F["R"])
F = {k: v[ok] for k, v in F.items()}
F["margin"] = F["X"] - F["tau"]
cal = F["part"] > 0; y = F["in_refs"] > 0
SG = {"margin": 1, "R": 1, "cap_lp": 1, "cap_margin": 1, "cap_vis_gain": 1, "cap_entropy": -1, "cap_lp_null": 1, "cap_rel_pos": -1, "cons": 1, "beam": 1,
      "vqa_word": 1, "vqa_ens": 1, "itm_full": 1, "itm_drop": 1, "itm_crop_att": 1, "det_area": 1, "agree_mass": 1, "agree_excess": 1, "agree_dens": 1,
      "agree_iou": 1, "agree_soft": 1, "map_ent": -1, "look_excess": 1, "map_share": -1, "rank1": -1, "grp_best": 1, "grp_region": 1}
def centre(s, k, fit):
    """Subtract the class mean (B_fit, shrunk): removes 'this class is usually mentioned'."""
    m = s[fit].mean(); out = s.copy()
    for c in np.unique(k): 
        v = s[fit & (k == c)]; out[k == c] -= (v.sum() + 10 * m) / (len(v) + 10)
    return out
if __name__ == "__main__":
    print("claims cal/fit", cal.sum(), (~cal).sum(), "unmentioned share", 1 - y[cal].mean())
    # Truth proxies that never use the captioner. U+ = unmentioned but detector AND VQA say present; U- = both say absent.
    det_yes, det_no = F["margin"] > 1, F["margin"] < 0
    vq_yes, vq_no = F["vqa_word"] > .9, F["vqa_word"] < .5
    Up, Un = ~y & det_yes & vq_yes, ~y & det_no & vq_no
    print("B_cal n: mentioned", (y & cal).sum(), "U+", (Up & cal).sum(), "U-", (Un & cal).sum(), "| all B U+", Up.sum(), "U-", Un.sum())
    print(f"{'signal':14s} {'mention label (cal)':24s} {'class-centred':24s} {'MENTION: M vs U+ (all B)':26s} {'TRUTH: U+ vs U- (all B)':26s} rho(#refs|M)")
    from scipy.stats import spearmanr
    ri = F["ri"]
    for n, sg in SG.items():
        s = sg * F[n]; sc = centre(s, F["k"], ~cal)
        a = boot(lambda w: auc(s[cal], y[cal], w), ri[cal], 300); b = boot(lambda w: auc(sc[cal], y[cal], w), ri[cal], 300)
        m1 = (y & det_yes & vq_yes) | Up; c = boot(lambda w: auc(s[m1], y[m1], w), ri[m1], 300)
        m2 = Up | Un; d = boot(lambda w: auc(s[m2], Up[m2], w), ri[m2], 300)
        print(f"{n:14s} {fmt(a):24s} {fmt(b):24s} {fmt(c):26s} {fmt(d):26s} {spearmanr(s[y], F['cnt'][y])[0]:+.2f}")
