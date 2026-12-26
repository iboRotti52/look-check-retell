"""What carries the gain of "say"? cocofit images with stored pools. CIDEr/CHAIR, CPU."""
from deep import *
S = ["cocofit0", "cocofit1", "cocofit2"]; D, E, Q, eyes = {}, {}, {}, []
for s in S: e = Eyes(s); d = load(s); eyes.append(e); D |= d; E |= {i: e for i in d}; Q |= pools(s)
setup(eyes); ids = sorted(i for i in Q if len(Q[i]) >= 20); man = {i: coco.row(i) for i in ids}; beam = {i: D[i]["beam"] for i in ids}; base = ev({i: D[i]["lcr"] for i in ids}, beam, man, metric); boot = np.random.default_rng(415).integers(0, len(ids), (1000, len(ids))); other = dict(zip(ids, np.roll([i for i in ids], 7)))
text = lambda i, t: bleu_ok(t) and spelling.broken(t, LEX) is None
check = lambda i, t: all(p >= .5 for p in E[i].objects(i, t).values()) and all(p >= .2 for p in E[i].verbs(i, t).values())
def row(name, keep, sc, a=1, lcr=True):
    c = {}
    for i in ids:
        T = ([D[i]["lcr"]] if lcr else [beam[i]]) + [t for t in Q[i] if keep(i, t)]; top = max(Q[i].values()); c[i] = max(T, key=lambda t: math.log(sc(i, t) + .05) + a * Q[i].get(t, top))
    m = ev(c, beam, man, metric); d = m[:, 0] - base[:, 0]; q = np.quantile(d[boot].mean(1), [.025, .975]); print(f"{name:42s} CIDEr {m[:,0].mean():.4f} {d.mean():+.4f} [{q[0]:+.3f};{q[1]:+.3f}] CHAIR_i {100*m[:,2].sum()/m[:,1].sum():.2f} recall {100*m[:,5].sum()/m[:,4].sum():.1f}", flush=True)
sc = lambda i, t: score(E[i], i, t)
row("say", lambda i, t: text(i, t) and check(i, t), sc); row("say, no Check in the pool, draft not LCR", text, sc, lcr=False); row("say, nothing else at all", lambda i, t: True, sc, lcr=False)
row("say, another picture's eye", lambda i, t: text(i, t) and check(i, t), lambda i, t: score(E[other[i]], other[i], t)); row("no eye score", lambda i, t: text(i, t) and check(i, t), lambda i, t: 1.)
row("words known to the eye only", lambda i, t: text(i, t) and check(i, t) and all(p is not None for _, p in E[i].use(i, t)), sc)
mean = {w: float(np.mean([v[k] for e in eyes for v in e.w.values()])) for w, k in eyes[0].at.items()}
def prior(i, t):
    q = E[i].use(i, t); a = np.array([IDF.get(w, IDF[None]) for w, _ in q]); u = np.array([mean.get(w, 0) for w, _ in q]); return float((a * a * u).sum() / (math.sqrt((a * a).sum()) + 1e-9)) if len(q) else 0.
row("style only: average use of the words", lambda i, t: text(i, t) and check(i, t), prior)
