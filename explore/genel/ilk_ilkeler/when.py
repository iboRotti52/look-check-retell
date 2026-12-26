"""When does "say" win with the judge? Thresholds from judge 1 (cocofit), read on judge 2 (cocodev)."""
from choose import *
setup([Eyes(f"cocofit{k}") for k in range(3)]); eyes = {}
def rows(tag):
    o = ROOT / "output/judge" / tag; K, J = cache.load_json(o / "key.json")["items"], cache.load_json(o / "labels.json"); out = []
    for n, k in enumerate(K):
        s = k["id"].split("_")[0]; eyes.setdefault(s, Eyes(s)); E = eyes[s]; g = {a: J[str(n + 1)][k["letters"][a]] for a in k["letters"]}; i = k["id"]; a, b = score(E, i, k["LCR"]), score(E, i, k["say"])
        q = E.use(i, k["LCR"]); known = [(w, p) for w, p in q if p is not None]; lost = [p for w, p in known if w not in k["say"].split()]
        out.append(dict(d=g["say"]["score"] - g["LCR"]["score"], lcr=g["LCR"]["score"], s0=a, s1=b, gain=math.log((b + .05) / (a + .05)), minuse=min([p for _, p in known], default=1), meanuse=np.mean([p for _, p in known]) if known else 0, oov=sum(p is None for _, p in q), lost=min(lost, default=1), dlen=len(k["say"].split()) - len(k["LCR"].split()), touched=k["B0"] != k["LCR"], bad=g["LCR"]["absent"] + g["LCR"]["broken"], abs=g["say"]["absent"] - g["LCR"]["absent"]))
    return out
F, V = rows("ilk_ilkeler_say"), rows("ilk_ilkeler_dev"); from scipy.stats import spearmanr
for g in ("s0", "s1", "gain", "minuse", "meanuse", "oov", "lost", "dlen", "touched", "lcr"): print(f"{g:8s} rank correlation with the judge's gain: cocofit {spearmanr([r[g] for r in F], [r['d'] for r in F])[0]:+.2f}  cocodev {spearmanr([r[g] for r in V], [r['d'] for r in V])[0]:+.2f}")
def show(name, f):
    for nm, X in (("fit", F), ("dev", V)):
        d = np.array([r["d"] for r in X if f(r)]); b = d[np.random.default_rng(1).integers(0, len(d), (4000, len(d)))].mean(1) if len(d) else np.zeros(2); print(f"{name:34s} {nm} n {len(d):3d} better/worse {(d>0).sum()}/{(d<0).sum()} mean {d.mean() if len(d) else 0:+.2f} [{np.quantile(b,.025):+.2f};{np.quantile(b,.975):+.2f}] absent {sum(r['abs'] for r in X if f(r)):+d}")
for t in (.75, 1, 1.5, 2, 3): show(f"LCR's score under {t}", lambda r: r["s0"] < t)
for t in (.25, .5, .75, 1): show(f"gain over {t}", lambda r: r["gain"] > t)
show("touched by LCR already", lambda r: r["touched"]); show("not touched", lambda r: not r["touched"]); show("judge: LCR had a fault", lambda r: r["bad"]); show("judge: LCR had none", lambda r: not r["bad"])
