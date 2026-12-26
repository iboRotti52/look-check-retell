"""Natural (not synthetic) naming errors: does the name memory find and repair them better than S4? Exploratory.

A dispute = no reference uses the claimed name, >=2 references use a mutually exclusive one. A rename is 'right' if the new
name is in the references; it is 'certain harm' if the old name was. Threshold comes from B_fit only (cost: confirmed
claims touched <= alpha), results are read on B_cal and, for the leave-image-out memory, also on all of B.

    OMP_NUM_THREADS=2 LCR_DEVICE=cpu .venv/bin/python explore/evidence/rename.py
"""
from memory import *
K, T = 30, .05
def rivals(E):
    """Memory's best exclusive rival and its log-odds against the claimed name."""
    B = np.where(bank)[0]; kb, rb, EB = k[B], ri[B], E[B]; sub, od = np.full(len(k), -1), np.full(len(k), -9.)
    for s in range(0, len(k), 512):
        S = E[s:s + 512] @ EB.T; S[ri[s:s + 512][:, None] == rb[None]] = -9; t = np.argpartition(-S, K, 1)[:, :K]
        for a, idx in enumerate(t):
            i = s + a; w = np.exp((S[a, idx] - S[a, idx].max()) / T); votes = np.bincount(kb[idx], w, len(CLASSES)); own = votes[k[i]]; votes = votes * M[k[i]]
            j = int(votes.argmax()); sub[i], od[i] = j, np.log((votes[j] + .5) / (own + .5))
    return sub, od
rows = load("A_B_lcr4.json"); act = F["action"]
s4sub = np.array([CLASS_INDEX.get(next(x for x in rows[r]["claims"] if x["cls"] == CLASSES[c])["rec_att"]["substitute"], -1) for r, c in zip(ri, k)]) if False else None
from lcr.vocab import CLASS_INDEX
s4sub = np.array([CLASS_INDEX.get(next(x for x in rows[r]["claims"] if x["cls"] == CLASSES[c])["rec_att"]["substitute"], -1) for r, c in zip(ri, k)])
inref = lambda s: np.array([a >= 0 and CNT[r][a] > 0 for r, a in zip(ri, s)]); anyref = F["cnt"] > 0
def show(name, touch, sub, part):
    t = touch & part; g = inref(sub)
    f = lambda w: [(w * t).sum(), (w * (t & g & ~anyref)).sum() / max((w * t).sum(), 1e-9), (w * (t & anyref)).sum() / max((w * t).sum(), 1e-9),
                   (w * (t & disputed)).sum() / max((w * (disputed & part)).sum(), 1e-9), (w * (t & disputed & g)).sum() / max((w * (disputed & part)).sum(), 1e-9)]
    p, lo, hi = boot(f, ri, 500)
    print(f"  {name:34s} renamed {int(p[0]):4d} | right name {p[1]:.2f}[{lo[1]:.2f},{hi[1]:.2f}] | old name was in refs {p[2]:.2f}[{lo[2]:.2f},{hi[2]:.2f}] | disputes caught {p[3]:.2f}[{lo[3]:.2f},{hi[3]:.2f}] | repaired {p[4]:.2f}[{lo[4]:.2f},{hi[4]:.2f}]")
s_l, o_l = rivals(E["look"]); s_b, o_b = rivals(E["best"]); both = np.minimum(o_l, o_b)
if __name__ == "__main__":
    print("disputes all/cal", disputed.sum(), (disputed & cal).sum()); setm = M[k].any(1)
    S4 = act == 2
    for lab, part in (("B_cal", cal), ("all B (memory leaves own image out; S4 was calibrated on all B)", np.ones(len(k), bool))):
        print(lab); show("S4 replace", S4, s4sub, part)
        for a in (.01, .02, .03):
            for n, o, s in (("memory at claim's box", o_b, s_b), ("memory at Look box", o_l, s_l), ("memory, both boxes agree", np.where(s_l == s_b, both, -9), s_l)):
                th = np.sort(o[~cal & anyref & setm])[::-1][int(a * (~cal & anyref & setm).sum())]
                show(f"{n} a={a}", (o > max(th, 0)) & setm, s, part)
        show("S4 replace AND memory prefers rival", S4 & (np.maximum(o_l, o_b) > 0), s4sub, part); show("S4 replace, memory disagrees", S4 & (np.maximum(o_l, o_b) <= 0), s4sub, part)
        show("S4 replace, memory's name", S4 & (o_l > 0), s_l, part)
    print("\nS4 actions by kind: share unmentioned / VQA<.5 / VQA>.9")
    for a, nm in ((2, "replace"), (3, "remove")):
        for st in (0, 1):
            q = (act == a) & (F["stuff"] == st); print(f"  {nm} {'stuff' if st else 'thing'} n={q.sum()} unmentioned {(~y[q]).mean():.2f}  VQA<.5 {(v[q]<.5).mean():.2f}  VQA>.9 {(v[q]>.9).mean():.2f}")
