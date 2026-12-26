"""Direction A: which of the stored captions would people say of this picture? CIDEr, CHAIR and oracles. CPU, no judge.   python choose.py cocofit0 cocofit1 cocofit2"""
from pool import *
import eye_law
ev = eye_law.ev()
IDF = {}
def setup(eyes):
    n = eyes[0].at; m = np.mean([v for e in eyes for v in e.w.values()], 0); IDF.update({w: -math.log(max(m[k], 1e-4)) for w, k in n.items() if w[0] != "?"}); IDF[None] = max(IDF.values())
def score(E, i, t):
    """expected overlap with a human caption: sum idf^2 use / |caption|; no parameter, no label of this image"""
    q = E.use(i, t); a = np.array([IDF.get(w, IDF[None]) for w, _ in q]); u = np.array([p or 0. for _, p in q]); return float((a * a * u).sum() / (math.sqrt((a * a).sum()) + 1e-9)) if len(q) else 0.
def main(S):
    D, E, eyes = {}, {}, []
    for s in S:
        e = Eyes(s); d = load(s); eyes.append(e); D |= d; E |= {i: e for i in d}
    setup(eyes); man = {i: coco.row(i) for i in D}; ids = list(D); src = [s for s in D[ids[0]]]; full = {s: {i: D[i].get(s, D[i]["beam"]) for i in ids} for s in src}
    m = {s: ev(full[s], full["beam"], man, metric) for s in src}; sc = {s: np.array([score(E[i], i, full[s][i]) for i in ids]) for s in src}; ok = {s: np.array([all(p >= .5 for p in E[i].objects(i, full[s][i]).values()) and spelling.broken(full[s][i], LEX) is None for i in ids]) for s in src}
    boot = np.random.default_rng(415).integers(0, len(ids), (1000, len(ids)))
    def show(name, pick):
        c = np.array([m[src[k]][n] for n, k in enumerate(pick)]); d = c[:, 0] - m["lcr"][:, 0]; q = np.quantile(d[boot].mean(1), [.025, .975]); print(f"{name:34s} CIDEr {c[:,0].mean():.4f} ({d.mean():+.4f} [{q[0]:+.4f};{q[1]:+.4f}] to lcr) CHAIR_i {100*c[:,2].sum()/c[:,1].sum():.2f} recall {100*c[:,5].sum()/c[:,4].sum():.1f} not lcr's words {np.mean([full[src[k]][i]!=full['lcr'][i] for k,i in zip(pick,ids)]):.2f}", flush=True)
    for s in src: show(s, [src.index(s)] * len(ids))
    print("corr(score, CIDEr) within image", np.mean([np.corrcoef([sc[s][n] for s in src], [m[s][n, 0] for s in src])[0, 1] for n in range(len(ids)) if np.std([sc[s][n] for s in src]) > 0 and np.std([m[s][n, 0] for s in src]) > 0]).round(3))
    own = [s for s in ("lcr", "beam", "s1", "s2", "n1", "n2") if s in src]; every = [s for s in src]
    for nm, G in (("own", own), ("all captioners", every)) if len(every) > len(own) else (("own", own),):
        j = [src.index(s) for s in G]; X = np.stack([sc[s] for s in G], 1); O = np.stack([ok[s] for s in G], 1); C = np.stack([m[s][:, 0] for s in G], 1)
        show(nm + ": oracle CIDEr", [j[k] for k in C.argmax(1)]); show(nm + ": eye", [j[k] for k in X.argmax(1)]); show(nm + ": eye, believed", [j[k] for k in np.where(O, X, X - 100).argmax(1)])
        for r in (1.1, 1.25, 1.5): show(nm + f": eye, believed, {r} x lcr", [j[k] if x[k] > r * x[0] else j[0] for k, x in zip(np.where(O, X, X - 100).argmax(1), X)])
        show(nm + ": random", [j[k] for k in np.random.default_rng(1).integers(0, len(G), len(ids))])
LEX = spelling.lexicon()
if __name__ == "__main__": main(sys.argv[1:])
