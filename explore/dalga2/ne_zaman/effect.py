"""Where the 'selection' comes from, what a flag would change in random captions, and the pair gate over the three say rounds. CPU."""
import pairs as PP
from limits import *
from price import *
F, D = fit & judged & ~cens, ~fit & judged; p = LOG().fit(X[F], y[F]).predict_proba(X)[:, 1]
print("\n== composition: cocodev verdicts, one kind of fault against clean captions")
ab = np.array([np.mean([q["absent"] or 0 for q in r["r"] if q["judge"] != "form"] or [0]) >= .5 for r in T]); br = np.array([np.mean([q["broken"] or 0 for q in r["r"] if q["judge"] != "form"] or [0]) >= .5 for r in T]); cl = D & ~y
for nm, z in (("absent object", D & y & ab), ("broken", D & y & br & ~ab), ("other (action, count, attribute, vague)", D & y & ~ab & ~br)): print(f"  {nm:40s} n {z.sum():4d} share of the faulty {z.sum()/(D&y).sum():.2f} AUROC {auc(np.r_[np.ones(z.sum()), np.zeros(cl.sum())], np.r_[p[z], p[cl]]):.3f}")
cnt = np.array([bool(f and f["kinds"]["count"]) for f in form]); z = rand & ~(yr & cnt); print("  random captions without the count faults: AUROC", round(auc(yr[z], p[z]), 3), ci(yr[z], p[z], ids[z]), "n faulty", yr[z].sum())
for nm, z in (("random captions also judged in a round of changed ones", rand & judged), ("random captions in no other round", rand & ~judged)): print(f"  {nm}: n {z.sum()} faulty {yr[z].mean():.2f} AUROC {auc(yr[z], p[z]):.3f} {ci(yr[z], p[z], ids[z])}")
print("\n== random captions after LCR (200): flag the k most doubted and say them again. Repair and damage rates from another reading")
pr, yy = p[rand], yr[rand]; o = np.argsort(-pr); N = len(yy)
for nm, a, b, fix, harm in (("rates of cocodev", 1.47, .43, 7 / 15, 7 / 35), ("both rounds", 1.56, .06, 22 / 34, 6 / 70)):
    print(" ", nm)
    for k in (10, 20, 40, 60, 200): h = yy[o[:k]].sum(); print(f"    flag {k/N:4.0%}: precision {h/k:.2f} reach {h/yy.sum():.2f} | points per flagged caption {(h*a-(k-h)*b)/k:+.2f}, per random caption {(h*a-(k-h)*b)/N:+.3f} | faulty {yy.mean():.1%} -> {(yy.sum()-h*fix+(k-h)*harm)/N:.1%}")
    print(f"    perfect detector: faulty -> {(yy.sum()*(1-fix))/N:.1%}, {yy.sum()*a/N:+.3f} per random caption")
print("\n== pair gate, all three say rounds together")
x, P, _ = PP.data(); XX = np.array([PP.f(x, i, a, b) for i, _, a, b, _ in P]); d = np.array([q[4] for q in P], float); pid = np.array([q[0] for q in P]); Q = list(PP.targets()); U = np.unique([q[1] for q in Q])
S = []
for seed in range(5):
    g = PP.folds(pid, 10, seed); of = dict(zip(pid, g)); M = {k: PP.train(XX[g != k], d[g != k], pid[g != k], seed)[0] for k in range(10)}; S.append([M[of[i]](PP.f(x, i, a, b)[None])[0] for _, i, a, b, *_ in Q])
S = np.array(S); dd = np.array([q[4] for q in Q], float); I = [q[1] for q in Q]; tag = np.array([q[0] for q in Q])
for s in range(5): c = S[s] > 0; print("  division", s, {t[12:]: f"{(dd[c&(tag==t)]>0).sum()}/{(dd[c&(tag==t)]<0).sum()} {np.where(c,dd,0)[tag==t].mean():+.2f}" for t in np.unique(tag)}, "all", f"{(dd[c]>0).sum()}/{(dd[c]<0).sum()}", "gate - always", round(np.where(c, 0, -dd).mean(), 3), PP.boot(np.where(c, 0, -dd), I), "refused", f"{(dd[~c]>0).sum()}/{(dd[~c]<0).sum()}")
