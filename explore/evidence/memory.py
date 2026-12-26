"""Look-grounded name memory: what did people call regions that look like this one?

Bank: B_fit claims whose word people also used (reference-confirmed). Look ties each word to a box, so the bank is
(box embedding, name) pairs; no training. A new claim is scored by its nearest regions' names. For B_fit claims the own
image is left out. Detector embeddings only; the captioner's probabilities are not used. Exploratory.

    OMP_NUM_THREADS=2 LCR_DEVICE=cpu .venv/bin/python explore/evidence/memory.py
"""
from common import *
from signals import F, y, cal, centre
from lcr.vocab import CLASSES
from lcr import region_evidence as re_
b = json.loads((ROOT / "results/lcr_check4_bundle.json").read_text()); M = re_.set_matrix(b["confusion"])
z = np.load(OUT / "feats.npz"); ri, k, m, v = F["ri"].astype(int), F["k"].astype(int), F["margin"], F["vqa_word"]
CNT, scene, XR, tau, img_cal = z["refcnt"], z["scene"], z["imgXR"], z["tau_all"], z["img_cal"]


def region_embeddings():
    f = OUT / "emb.npz"
    if f.exists(): return dict(np.load(f))
    owl = mmap_npz(ROOT / "data/cache/owl/train.npz"); rows = load("A_B_lcr4.json"); E1, Eb = [], []
    q = np.load(ROOT / "data/cache/owl" / b["query_file"]).astype(np.float32)
    for r, c in zip(ri, k):
        i = int(rows[r]["id"].rsplit("_", 1)[1]); n = int(owl["count"][i]); rec = next(x for x in rows[r]["claims"] if x["cls"] == CLASSES[c])["rec_att"]
        e = np.array(owl["embeds"][i, :n], np.float32); lg = (e @ q[c] + owl["shift"][i, :n]) * owl["scale"][i, :n]
        E1.append(e[rec["region_indices"][0]]); Eb.append(e[int(np.argmax(lg))])
    nz = lambda a: np.array(a) / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    np.savez(f, look=nz(E1).astype(np.float32), best=nz(Eb).astype(np.float32)); return dict(np.load(f))


def vote(E, bank, K=30, T=.05):
    """log-odds that similar regions carried the claimed name rather than a mutually exclusive one, and the plain share."""
    B = np.where(bank)[0]; kb, rb, EB = k[B], ri[B], E[B]; prior = np.bincount(kb, minlength=len(CLASSES)) / len(B)
    odds, share = np.zeros(len(k)), np.zeros(len(k))
    for s in range(0, len(k), 512):
        S = E[s:s + 512] @ EB.T; S[ri[s:s + 512][:, None] == rb[None]] = -9
        t = np.argpartition(-S, K, 1)[:, :K]
        for a, idx in enumerate(t):
            i = s + a; w = np.exp((S[a, idx] - S[a, idx].max()) / T); c = kb[idx]
            p = w[c == k[i]].sum(); r = w[M[k[i]][c]].sum(); share[i] = p / w.sum()
            odds[i] = np.log((p + .5) / (r + .5))
    return odds, np.log((share + .02) / (prior[k] + .02))


def scene_support(K=50):
    """How often the detector finds the class in images that look alike (B_fit neighbours); no references."""
    det = XR >= np.where(np.isfinite(tau), tau, np.inf); fit = np.where(~img_cal)[0]; base = det[fit].mean(0); out = np.zeros(len(k)); ment = np.zeros(len(k))
    for i in range(len(k)):
        s = scene[fit] @ scene[ri[i]]; s[fit == ri[i]] = -9; t = fit[np.argpartition(-s, K)[:K]]
        out[i] = np.log((det[t, k[i]].mean() + .02) / (base[k[i]] + .02)); ment[i] = (CNT[t, k[i]] > 0).mean()
    return out, ment


E = region_embeddings(); bank = (~cal) & y
F["mem_look"], F["mem_look_share"] = vote(E["look"], bank); F["mem_best"], F["mem_best_share"] = vote(E["best"], bank)
F["scene_det"], F["scene_mention"] = scene_support()
# Human-derived label that does not depend on salience: people DID name the object, but with a mutually exclusive word.
rival2 = np.array([(CNT[r][M[c]] >= 2).any() for r, c in zip(ri, k)]); has = M[k].any(1)
disputed = ~y & rival2; confirmed = y & (F["cnt"] >= 2) & has; omitted = ~y & has & ~rival2 & np.array([(CNT[r][M[c]] == 0).all() for r, c in zip(ri, k)])
if __name__ == "__main__":
    np.savez(OUT / "mem.npz", **{n: F[n] for n in ("mem_look", "mem_look_share", "mem_best", "mem_best_share", "scene_det", "scene_mention")}, disputed=disputed, confirmed=confirmed, omitted=omitted)
    print("name label: confirmed", confirmed.sum(), "disputed", disputed.sum(), "omitted", omitted.sum(), "| B_cal", (confirmed & cal).sum(), (disputed & cal).sum(), (omitted & cal).sum())
    from collections import Counter; print(Counter(CLASSES[c] for c in k[disputed]).most_common(12))
    print(f"{'signal':15s} {'mention, B_cal':24s} {'NAME right (disputed), B_cal':28s} {'same, within class, B_cal':26s} {'omitted vs confirmed B_cal':26s} VQA yes/no among unmentioned (all B)")
    for n in ["margin", "R", "rank1", "cap_lp", "cap_lp_null", "cap_vis_gain", "cap_entropy", "cons", "vqa_word", "itm_crop_att", "agree_excess", "agree_iou", "agree_soft", "map_share", "mem_look", "mem_look_share", "mem_best", "mem_best_share", "scene_det", "scene_mention"]:
        s = F[n] * (-1 if n in ("rank1", "cap_entropy", "map_share") else 1); sc = centre(s, k, ~cal & (confirmed | disputed))
        a, c, u = cal & (confirmed | disputed), cal & (confirmed | omitted), ~y & ((v > .9) | (v < .5))
        print(f"{n:15s} {fmt(boot(lambda w: auc(s[cal], y[cal], w), ri[cal], 300))}  {fmt(boot(lambda w: auc(s[a], confirmed[a], w), ri[a], 300)):28s} {fmt(boot(lambda w: auc(sc[a], confirmed[a], w), ri[a], 300)):26s} {fmt(boot(lambda w: auc(s[c], confirmed[c], w), ri[c], 300)):26s} {fmt(boot(lambda w: auc(s[u], v[u] > .9, w), ri[u], 300))}")
