"""S4 thresholds: in-sample vs held-out, random absence vs claimed-but-unsupported, and what the 'clean swap' gain rests on."""
import sys, importlib, zipfile, struct, collections; sys.path[:0] = [".", "scripts"]
import numpy as np
from lcr import cache, calibrate, claims, config, data, region_evidence as re, trust
from lcr.vocab import CLASSES, CLASS_INDEX, KIND
s43 = importlib.import_module("43_check_fix")
f = config.CACHE / "owl/train.npz"; z = np.load(f)
def member(name):                                             # stored (uncompressed) npz member as a memmap
    i = zipfile.ZipFile(f).getinfo(name + ".npy")
    with open(f, "rb") as h:
        h.seek(i.header_offset + 26); a, b = struct.unpack("<HH", h.read(4)); h.seek(i.header_offset + 30 + a + b)
        np.lib.format.read_magic(h); shape, fo, dt = np.lib.format.read_array_header_1_0(h); off = h.tell()
    return np.memmap(f, dt, "r", off, shape)
E_, count, shift, scale = member("embeds"), z["count"], z["shift"], z["scale"]
rows = cache.load_json(config.CACHE / "pipeline/A_B_lcr4.json")
q = np.load(config.CACHE / "owl/class_queries_single.npy").astype(np.float32); M = re.set_matrix(re.CONFUSION_CLEAN)
C = len(CLASSES); X = np.full((len(rows), C), -np.inf); I = X.copy(); cnt = np.zeros((len(rows), C), int)
for r, row in enumerate(rows):
    i = int(row["id"].rsplit("_", 1)[1]); n = int(count[i])
    lg = re.proposal_logits(dict(embeds=np.asarray(E_[i, :n]), shift=shift[i, :n], scale=scale[i, :n]), q)
    I[r] = lg.max(0); X[r] = re.rival_matrix(lg, M, 2.0).max(0)
    for t in data.references(row["id"]):
        for c in claims.reference_classes([t]): cnt[r, CLASS_INDEX[c]] += 1
men = cnt > 0; fold = np.array([calibrate.fold_of(r["id"]) for r in rows]); cal = np.array([re.partition(r["id"]) == "cal" for r in rows])
def oof(Z, lam):
    T = np.empty((len(rows), C))
    for k in range(5): T[fold == k] = re.fit_rival_np(Z[fold != k], men[fold != k], cnt[fold != k], lam)
    return T
tau_all = re.fit_rival_np(X, men, cnt, 2.5); tau_fit = re.fit_rival_np(X[~cal], men[~cal], cnt[~cal], 2.5); To = oof(X, 2.5); Tn = oof(I, 3)
xs = [dict(ri=r, id=row["id"], cls=c["cls"], kind=c["kind"], ok=c["cls"] in [CLASSES[j] for j in np.flatnonzero(men[r])],
           skip=c["rec_att"]["action"] == "skip", act=c["rec_att"]["action"], blip_alts=c["blip_alts"])
      for r, row in enumerate(rows) for c in row["claims"] if c["kind"] != "person"]
ri = np.array([x["ri"] for x in xs]); k = np.array([CLASS_INDEX[x["cls"]] for x in xs]); ok = np.array([x["ok"] for x in xs])
use = ~np.array([x["skip"] for x in xs]); thing = np.array([x["kind"] == "thing" for x in xs])
rec = np.array([x["act"] in ("replace", "remove") for x in xs])
print("tau reproduces bundle:", np.nanmax(np.abs(tau_all - np.array([np.nan if t is None else t for t in cache.load_json(re.BUNDLE_PATH)["tau"]]))))
print("claims", len(xs), "recomputed contradictions equal records:", int(((X[ri, k] < tau_all[k]) & use == rec).sum()), "of", len(xs))
for name, con, g in (("all B, in-sample tau", X[ri, k] < tau_all[k], use), ("all B, out of fold", X[ri, k] < To[ri, k], use),
                     ("B_cal, bundle tau", X[ri, k] < tau_all[k], use & cal[ri]), ("B_cal, tau from B_fit only", X[ri, k] < tau_fit[k], use & cal[ri])):
    c = con & g; print(f"{name:28s} contradicted {c.sum():3d} of {g.sum()}, supported {(c & ok).sum():3d}, proxy-wrong {(c & ~ok).sum():3d}, precision {(c & ~ok).sum() / c.sum():.3f}, thing false alarms {100*(c&ok&thing).sum()/(g&ok&thing).sum():.2f}%, recall of proxy-wrong {100*(c&~ok).sum()/(g&~ok).sum():.1f}%")
# the negatives used for tau (random unmentioned class) against the negatives met in use (claimed, unsupported)
sel = use & thing & ~ok; w = np.bincount(k[sel], minlength=C)
rnd = [np.mean(X[~men[:, j], j] < tau_all[j]) for j in range(C) if w[j]]
print(f"below tau: random unmentioned images {100*np.average(rnd, weights=w[w > 0]):.1f}% (weighted to the same classes) | claimed but unsupported {100*np.mean(X[ri, k][sel] < tau_all[k][sel]):.1f}% (n={sel.sum()})")
# clean swaps
refs = {row["id"]: {CLASSES[j] for j in np.flatnonzero(men[r])} for r, row in enumerate(rows)}
sw = s43.swap_labels(xs, refs); m = sw >= 0; clo = np.array([re.GROUP[x["cls"]] == "clothing" for x in xs]); clean = m & M[k, np.maximum(sw, 0)] & ~clo
top = collections.Counter(x["cls"] for x, g in zip(xs, clean) if g); print("clean swaps", clean.sum(), top.most_common(4))
dog = k == CLASS_INDEX["dog"]
for name, g in (("dog", clean & dog), ("not dog", clean & ~dog), ("cross-set / no rival", m & ~M[k, np.maximum(sw, 0)])):
    a, b = X[ri, np.maximum(sw, 0)] < To[ri, np.maximum(sw, 0)], I[ri, np.maximum(sw, 0)] < Tn[ri, np.maximum(sw, 0)]
    print(f"caught, {name}: n {g.sum()} with rival term {100*a[g].mean():.1f}%, without {100*b[g].mean():.1f}%")
# real, naturally occurring proxy-wrong claims: does the rival term help there?
for name, Z, T in (("with rival", X, To), ("without", I, Tn)):
    c = (Z[ri, k] < T[ri, k]) & use; s = T[ri, k]*0 + Z[ri, k] - T[ri, k]; g = use & thing & np.isfinite(s)
    print(f"real drafts, {name}: contradicted {c.sum()}, precision {(c&~ok).sum()/c.sum():.3f}, thing AUROC of margin {calibrate.auroc(s[g], ok[g]):.3f}")
a, b = X[ri, k] - To[ri, k], I[ri, k] - Tn[ri, k]; g = use & thing & np.isfinite(a) & np.isfinite(b); u = ri[g]; rng = np.random.default_rng(415); d = []
idx = collections.defaultdict(list)
for t, i in enumerate(u): idx[i].append(t)
ims = list(idx); A, Bb, Y = a[g], b[g], ok[g]
for _ in range(400):
    s = np.concatenate([idx[ims[j]] for j in rng.integers(0, len(ims), len(ims))]); d.append(calibrate.auroc(A[s], Y[s]) - calibrate.auroc(Bb[s], Y[s]))
print("AUROC with rival minus without, real thing claims:", round(calibrate.auroc(A, Y) - calibrate.auroc(Bb, Y), 3), "image bootstrap 95%", np.quantile(d, [.025, .975]).round(3))
