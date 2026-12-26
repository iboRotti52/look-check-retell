"""Correction of 'mentioned vs right': the RIGHT contrast among unnamed claims is biased against salience, so read truth over ALL claims too. Exploratory."""
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    from evidence_final import *
yes, no = v > .9, v < .5; s1 = yes | no; s2 = (lab == "W") | (lab == "C")
for n, s in {**{x: O[x] for x in ("margin", "captioner", "LCR-A")}, "cap_lp": F["cap_lp"], "cons": F["cons"]}.items():
    f = lambda sel, t, wt: fmt(boot(lambda w: [auc(s[sel], t[sel], w * wt[sel]), auc(s[sel], t[sel], w * wt[sel]) - auc(O["margin"][sel], t[sel], w * wt[sel])], ri[sel], 500))
    print(f"{n:10s} truth over all claims, gain over margin: VQA {f(s1, yes, np.ones(len(k)))} | audit, pool-weighted {f(s2, lab == 'C', W)}")
