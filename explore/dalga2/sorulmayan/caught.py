"""What the frozen reader catches on the 200 random captions (single read): precision above the cut, kinds, and the 26 never-asked faults of kalan_hata. CPU. -> caught.json"""
from reader import *
setup([Eyes(f"cocofit{k}") for k in range(3)]); r = Reader(); cause = L(ROOT / "explore/genel/kalan_hata/causes.json")["survive"]; O = {}
ask = {n: k for k, v in cause.items() for n in v["items"]}; K, Y = L(J / "all_random/key.json")["items"], L(J / "all_random/labels.json")
for arm in ("LCR", "B0"):
    p = np.array([r.p(k["id"], norm(k[arm])) for k in K]); f = [Y[str(n + 1)][k["letters"][arm]] for n, k in enumerate(K)]; y = np.array([any(v.values()) for v in f]); d = p > r.cut; b = np.random.default_rng(415).integers(0, 200, (5000, 200)); pr = [y[k][d[k]].mean() for k in b if d[k].any()]
    O[arm] = dict(auc=boot(y, p), doubted=int(d.sum()), faulty=int((y & d).sum()), precision=[round(float(y[d].mean()), 2), *np.quantile(pr, [.025, .975]).round(2).tolist()], of=int(y.sum()), top={k: int(y[np.argsort(-p)[:k]].sum()) for k in (10, 20, 30, 40)}, kinds={k: [int(sum(v[k] and e for v, e in zip(f, d))), int(sum(v[k] for v in f))] for k in KINDS[1:]}); print(arm, O[arm])
    if arm == "LCR":
        c = {}
        for n, k in ask.items(): c.setdefault(k, [0, 0]); c[k][0] += bool(d[n - 1]); c[k][1] += 1
        O["causes caught"] = c; print(c); print("numbering agrees with the faulty set:", sorted(ask) == [n + 1 for n in np.flatnonzero(y)])
        for n in np.argsort(-p)[:int(d.sum())]: print("  X" if y[n] else "   ", round(p[n], 2), norm(K[n][arm]), [a for a, v in f[n].items() if v])
json.dump(O, open(HERE / "caught.json", "w"), indent=1)
