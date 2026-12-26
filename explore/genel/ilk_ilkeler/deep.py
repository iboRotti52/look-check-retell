"""Direction A with the captioner's full 50 captions, where they are stored (images on which some draft of cocofit was doubted: harder than average). CIDEr, CPU."""
from choose import *
def pools(split):
    o = {}
    for f in [L / f"draws_{split}.json"]: 
        for i, p in cache.load_json(f).items(): o.setdefault(i, {}).update({norm(t): v for t, v in p.items()})
    for t in ("", "-n1", "-n2"):
        f = R.Y.OUT / f"sys_{split}{t}.json"
        if f.exists():
            for kind in ("doubted", "rand"):
                for i, v in cache.load_json(f)[kind].items():
                    if v["pool"]: o.setdefault(i, {}).update(v["pool"])
    return o
def bleu_ok(t):
    ws = t.split(); return len(ws) >= 5 and ws[-1] not in {"a", "an", "the", "of", "in", "on", "with", "and", "to", "at", "by", "his", "her", "its", "their", "is", "are", "next", "while"}
def main(S):
    D, E, Q, eyes = {}, {}, {}, []
    for s in S:
        e = Eyes(s); d = load(s); q = pools(s); eyes.append(e); D |= d; E |= {i: e for i in d}; Q |= q
    setup(eyes); ids = sorted(i for i in Q if len(Q[i]) >= 20); man = {i: coco.row(i) for i in ids}; beam = {i: D[i]["beam"] for i in ids}; print(len(ids), "images, pool", np.mean([len(Q[i]) for i in ids]))
    good = lambda i, t: bleu_ok(t) and spelling.broken(t, LEX) is None and all(p >= .5 for p in E[i].objects(i, t).values()) and all(p >= .2 for p in E[i].verbs(i, t).values())
    T = {i: [D[i]["lcr"]] + [t for t in Q[i] if t != D[i]["lcr"] and good(i, t)] for i in ids}; SC = {i: np.array([score(E[i], i, t) for t in T[i]]) for i in ids}; lp0 = {i: np.array([Q[i].get(t, np.nan) for t in T[i]]) for i in ids}
    for i in ids: lp0[i] = np.where(np.isnan(lp0[i]), np.nanmax(lp0[i]) if not np.all(np.isnan(lp0[i])) else 0, lp0[i])
    ref = {}; res = lambda c: ev(c, beam, man, metric); base = res({i: D[i]["lcr"] for i in ids}); b0 = res(beam); boot = np.random.default_rng(415).integers(0, len(ids), (1000, len(ids)))
    def show(name, c):
        m = res(c); d = m[:, 0] - base[:, 0]; q = np.quantile(d[boot].mean(1), [.025, .975]); print(f"{name:26s} CIDEr {m[:,0].mean():.4f} {d.mean():+.4f} [{q[0]:+.4f};{q[1]:+.4f}] CHAIR_i {100*m[:,2].sum()/m[:,1].sum():.2f} recall {100*m[:,5].sum()/m[:,4].sum():.1f} changed {np.mean([c[i]!=D[i]['lcr'] for i in ids]):.2f} words {np.mean([len(c[i].split()) for i in ids]):.1f}", flush=True)
    show("beam", beam); show("lcr", {i: D[i]["lcr"] for i in ids}); show("most probable believed", {i: T[i][int(np.argmax(lp0[i]))] for i in ids})
    for a in (0, .25, .5, 1, 2, 4): show(f"log score + {a} lp", {i: T[i][int(np.argmax(np.log(SC[i] + .05) + a * lp0[i]))] for i in ids})
    from embed import consensus
    show("consensus of the pool", {i: T[i][int(np.argmax(consensus(T[i], list(Q[i]))))] for i in ids})
    for a in (.5, 1, 2):
        show(f"log score + {a} log cons", {i: T[i][int(np.argmax(np.log(SC[i] + .05) + a * np.log(consensus(T[i], list(Q[i])) + .01)))] for i in ids})
    cache.save_json({i: dict(T=T[i], s=SC[i].tolist(), lp=lp0[i].tolist()) for i in ids}, HERE / f"tmp/deep_{S[0]}.json")
if __name__ == "__main__": main(sys.argv[1:])
