"""Re-test B: number.py's rule, trained on all of cocofit, on the FINAL captions of cocodev (beam, GIT). Only stated "two", only upward, K = 3. CPU.
    python explore/dalga2/gecmis/two.py     # -> two_edits.json, tmp/two_texts.json"""
import sys
from collections import Counter
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "explore/roots/eylem_sayi"), str(ROOT)]
import json  # noqa: E402
rows = {s: r["system"] for s, r in json.load(open(HERE / "tmp/finals.json")).items()}       # finals.py first
import number as N  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
S, W = N.S, N.W; cache, coco = N.cache, N.coco; coco.register(); K = 3


def detected(ids, stems):
    """signals.detected with other files (it is tied to cocofit)."""
    load, name = np.load, lambda p: str(p); out = {}
    for s in stems:
        S.np.load = lambda p, *a, s=s, **k: load(str(p).replace("probe_own_cocofit0", f"probe_own_{s}"), *a, **k)
        z = [i for i in ids if i.startswith(s + "_")]
        try: out |= {i: q for i, q in S.detected(z).items()}
        finally: S.np.load = load
    return out


fit = [f"cocofit{k}_{n:04d}" for k in range(3) for n in range(1000)]; B = S.detected(fit); F = {s: W.finals(s) for s in ("beam", "n1", "n2")}; m = F["beam"][1]; hum = {i: [W.counts(t, m) for t in coco.row(i)["captions"]] for i in fit}; X, Y = [], []
for src, (C, _) in F.items():
    print(src, sum(i in C for i in fit), "cocofit captions")
    for i in (i for i in fit if i in C):
        for c, v in W.counts(C[i], m).items():
            if B[i].get(c):
                for h in hum[i]:
                    if c in h and not (h[c][1] and h[c][0] == 2): X.append(N.row(B[i][c], c, v)); Y.append(N.bucket(h[c]))
print(len(X), "training pairs"); g = HistGradientBoostingClassifier(max_iter=150, learning_rate=.06, max_leaf_nodes=12, min_samples_leaf=60, random_state=0).fit(np.array(X), np.array(Y))
dev = sorted({i for r in rows.values() for i in r}); D = detected(dev, ("cocodev0", "cocodev1")); print(len(D), "dev images with boxes"); E, n2, T = [], Counter(), []
for s, R in rows.items():
    for i, t in R.items():
        for c, v in W.counts(t, m).items():
            if v[1] is False and v[0] == 2:
                n2[s] += 1
                if not D[i].get(c): n2["no box"] += 1; continue
                p = g.predict_proba(np.array([N.row(D[i][c], c, v)]))[0]; ok = N.allowed(v); best = max((b for b in range(4) if b not in ok), key=lambda b: p[b]); ps = float(sum(p[b] for b in ok))
                T.append(dict(image=i, source=s, cls=c, stated=list(v), p=p.round(4).tolist(), p_stated=round(ps, 4), best=int(best), p_best=round(float(p[best]), 4), old=t, new=N.renumber(t, v[2], best) if best > 1 else None))
E = N.chosen([t for t in T if t["best"] > 1], K); E1 = N.chosen([t for t in T if t["best"] > 1], 1); print(dict(n2), "| K=3:", Counter(t["source"] for t in E), "| K=1:", Counter(t["source"] for t in E1))
for t in E: print(t["source"], t["image"], t["p"], "|", t["old"], "=>", t["new"])
cache.save_json(dict(stated_two=dict(n2), edits=E, all_two=T), HERE / "two_edits.json")
hum = {t["image"]: [W.counts(x, m).get(t["cls"]) for x in coco.row(t["image"])["captions"]] for t in E}
A = lambda v, b: any(True for _ in [0] if v and not (v[1] and v[0] == 2) and N.bucket(v) == b)
print("humans (proxy): edits where more people say", Counter("new" if a > o else "old" if o > a else "even" for t in E for a, o in [(sum(bool(v) and (N.bucket(v) >= 2 and not (v[1] and v[0] == 2)) for v in hum[t["image"]]), sum(bool(v) and v[0] == 2 and not v[1] for v in hum[t["image"]]))]))
cache.save_json({f"{'git' if 'git' in t['source'] else 'beam'}|{t['image']}": dict(LCR=t["old"], two=t["new"]) for t in E}, HERE / "tmp/two_texts.json")
