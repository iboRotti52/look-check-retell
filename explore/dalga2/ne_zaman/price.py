"""What does a repair of a flagged caption gain (a) and cost (b)? Judge's points of the blind rounds LCR against say; faulty/clean taken from ANOTHER round, so the label does not lend its noise to the gain. Needed precision = b / (a + b). CPU."""
from collections import defaultdict
from readings import *
R = readings(); by = defaultdict(list); rng = np.random.default_rng(415)
for r in R: by[r["id"], r["t"]].append(r)
def table(name, tags, old, new, where=lambda k: True):
    same, other = [], []
    for tag in tags:
        K, L = cache.load_json(J / tag / "key.json")["items"], cache.load_json(J / tag / "labels.json")
        for n, k in enumerate(K):
            if k[old] == k[new] or not where(k): continue
            o, w = L[str(n + 1)][k["letters"][old]], L[str(n + 1)][k["letters"][new]]; d = w["score"] - o["score"]; e = [r["y"] for r in by[k["id"], norm(k[old])] if r["tag"] != tag]
            same.append((k["id"], o["score"] <= 3, d, (w["score"] <= 3) - (o["score"] <= 3))); 
            if e: other.append((k["id"], np.mean(e) >= .5, d, (w["score"] <= 3) - (o["score"] <= 3)))
    for nm, q in (("label of the same reading", same), ("label of another reading", other)):
        if len(q) < 10: print(name, nm, "only", len(q)); continue
        f = np.array([x[1] for x in q]); d = np.array([x[2] for x in q], float); z = np.array([x[3] for x in q], float); ids = [x[0] for x in q]; at = defaultdict(list); [at[i].append(j) for j, i in enumerate(ids)]; U = sorted(at); B = []
        for _ in range(2000):
            ix = np.concatenate([at[U[j]] for j in rng.integers(0, len(U), len(U))]); a, b = d[ix][f[ix]], -d[ix][~f[ix]]
            if len(a) and len(b): B.append((a.mean(), b.mean(), np.clip(b.mean() / (a.mean() + b.mean()) if a.mean() + b.mean() > 0 else 1, 0, 1)))
        a, b = d[f].mean(), -d[~f].mean(); ci = np.quantile(B, [.025, .975], 0).round(2)
        print(f"{name:26s} {nm:26s} faulty n {f.sum():3d} {(d[f]>0).sum()}/{(d[f]<0).sum()} a {a:+.2f} {ci[:,0]} | clean n {(~f).sum():3d} {(d[~f]>0).sum()}/{(d[~f]<0).sum()} b {b:+.2f} {ci[:,1]} | needed precision {np.clip(b/(a+b),0,1):.2f} {ci[:,2]} | faulty captions: repaired {-(z[f]).sum():.0f} of {f.sum()}, spoilt {(z[~f]).sum():.0f} of {(~f).sum()}")
table("say, cocofit", ["ilk_ilkeler_say"], "LCR", "say"); table("say, cocodev", ["ilk_ilkeler_dev"], "LCR", "say"); table("say, both", ["ilk_ilkeler_say", "ilk_ilkeler_dev"], "LCR", "say"); table("say, doubted cocodev", ["ilk_ilkeler_doubt"], "LCR", "say"); table("draft -> say", ["ilk_ilkeler_say", "ilk_ilkeler_dev", "ilk_ilkeler_doubt"], "B0", "say")
table("draft -> LCR (all final)", ["final_beam", "final_git"], "B0", "LCR"); table("believed word rewritten", ["supheci_rand"], "B0", "LCR")
