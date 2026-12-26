"""Paired differences quoted in the report. Exploratory."""
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from evidence_final import *
for nm, w0 in (("unweighted", np.ones(len(k))), ("weighted", W)):
    for A, B_ in (("LCR-A", "margin"), ("LCR-A", "captioner")):
        print(f"audit RIGHT, {nm}: {A} - {B_}", fmt(boot(lambda w: auc(O[A][q], mc[q], w * w0[q]) - auc(O[B_][q], mc[q], w * w0[q]), ri[q], 1000)))
mine = R_["replace: memory; remove thing: VQA<.9"]; sh = lambda r, w: (w * (r & harm)).sum() / max((w * r).sum(), 1e-9)
for n in ("LCR-A", "LCR-A without stuff", "VQA<.9 on everything but stuff", "replace: commoner name; remove: VQA<.9"):
    print("certain harm, memory+VQA rule minus", n, "| all B", fmt(boot(lambda w: sh(mine, w) - sh(R_[n], w), ri, 1000)), "| B_cal", fmt(boot(lambda w: sh(mine & cal, w) - sh(R_[n] & cal, w), ri, 1000)))
o = np.sort(O["LCR-A"][rep | rem])[mine.sum() - 1]; eq = (rep | rem) & (O["LCR-A"] <= o); print("LCR-A at the same number touched", eq.sum(), "harm minus:", fmt(boot(lambda w: sh(mine, w) - sh(eq, w), ri, 1000)), "audit", (eq & (lab == "W")).sum(), (eq & (lab == "C")).sum())
for t_ in (.5, .7, .8, .9, .95): r = (rep & (F["mem_look"] < 0)) | (rem & th & (v < t_)); print("VQA cut", t_, "touched", r.sum(), "harm", round(sh(r, np.ones(len(k))), 3), "audit", (r & (lab == "W")).sum(), (r & (lab == "C")).sum())
from lcr.metrics import wilson
for n in ("S4 as is", "LCR-A", "replace: memory; remove thing: VQA<.9"): a_, c_ = (R_[n] & (lab == "W")).sum(), (R_[n] & (lab == "C")).sum(); print(n, "audit precision", a_, a_ + c_, wilson(int(a_), int(a_ + c_)), "unclear", (R_[n] & (lab == "U")).sum())
