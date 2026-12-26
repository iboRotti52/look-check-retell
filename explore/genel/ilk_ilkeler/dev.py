"""One reading of cocodev with the frozen rule "say" (weight 1, idf of cocofit); texts of judge 2. CPU."""
import deep
from deep import *
S = ["cocodev0", "cocodev1"]; setup([Eyes(f"cocofit{k}") for k in range(3)]); D, E, Q = {}, {}, {}
for s in S:
    e = Eyes(s); d = load(s); D |= d; E |= {i: e for i in d}; q = pools(s)
    for t in ("-git", "-vitgpt2", "-blipl", "-blip2"):
        for kind in ("doubted", "rand"):
            for i, v in cache.load_json(R.Y.OUT / f"sys_{s}{t}.json")[kind].items():
                if v["pool"]: q.setdefault(i, {}).update(v["pool"])
    Q |= q
ids = sorted(i for i in Q if len(Q[i]) >= 20); man = {i: coco.row(i) for i in ids}; beam = {i: D[i]["beam"] for i in ids}; lcr = {i: D[i]["lcr"] for i in ids}
good = lambda i, t: bleu_ok(t) and spelling.broken(t, LEX) is None and all(p >= .5 for p in E[i].objects(i, t).values()) and all(p >= .2 for p in E[i].verbs(i, t).values())
def pick(i, eye=True):
    T = [lcr[i]] + [t for t in Q[i] if good(i, t)]; top = max(Q[i].values()); return max(T, key=lambda t: (math.log(score(E[i], i, t) + .05) if eye else 0) + Q[i].get(t, top))
say = {i: pick(i) for i in ids}; prob = {i: pick(i, False) for i in ids}; boot = np.random.default_rng(415).integers(0, len(ids), (2000, len(ids))); m = {n: ev(c, beam, man, metric) for n, c in dict(B0=beam, LCR=lcr, probable=prob, say=say).items()}; out = dict(images=len(ids), changed=sum(say[i] != lcr[i] for i in ids))
for n, x in m.items():
    d = x[:, 0] - m["LCR"][:, 0]; out[n] = dict(CIDEr=float(x[:, 0].mean()), minus_LCR=[float(d.mean()), *np.quantile(d[boot].mean(1), [.025, .975]).tolist()], CHAIR_i=float(100 * x[:, 2].sum() / x[:, 1].sum()), recall=float(100 * x[:, 5].sum() / x[:, 4].sum())); print(n, out[n])
print(out["images"], out["changed"]); cache.save_json(out, HERE / "dev.json"); C = [i for i in ids if say[i] != lcr[i]]; C = sorted(C[k] for k in np.random.default_rng(21).permutation(len(C))[:100]); cache.save_json({"dev|" + i: dict(B0=beam[i], LCR=lcr[i], say=say[i]) for i in C}, HERE / "tmp/say_dev.json")
