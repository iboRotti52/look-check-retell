"""The smallest change: only where an object is already doubted, Retell takes the believed candidate that people would most likely say (log eye score + log-probability) instead of the first in order. Same candidates (Look's rewrite, cut, 50 own captions). CPU.
    python doubted.py fit | dev      # numbers; dev also writes tmp/doubted_texts_<split>.json for the blind judge"""
from choose import *
C = R.Y.C
def choose_say(E, i, word, home, pool):
    said = lambda t: set(metric.mentions(t)) - {"orange"}; ok = [t for t in pool if t and t != home and word not in said(t) and not C.broken(t, home) and spelling.broken(t, LEX) is None and len(t.split()) >= 5 and all(p >= .5 for p in E.objects(i, t).values()) and all(p >= .2 for p in E.verbs(i, t).values())]
    return max(ok, key=lambda t: math.log(score(E, i, t) + .05) + pool[t]) if ok else None
def main(split):
    setup([Eyes(f"cocofit{k}") for k in range(3)]); out, tot = {}, {}
    G = dict(fit=dict(beam=["cocofit0", "cocofit1", "cocofit2"], n1=["cocofit0-n1"], n2=["cocofit0-n2"]), dev=dict(beam=["cocodev0", "cocodev1"], GIT=["cocodev0-git", "cocodev1-git"]))[split]
    for src, stems in G.items():
        now, new, draft, one, ids = {}, {}, {}, {}, []; look = 0
        for s in stems:
            E = Eyes(s.split("-")[0]); D = cache.load_json(R.Y.OUT / f"sys_{s}.json"); caps = R.rows(s); raw = {r["id"]: r["draft"] for r in cache.load_json(P / f"A_{s}_lcr4.json")}
            for i, v in D["doubted"].items():
                pool = v["pool"] | {v["edits"][k]: v["lp"][v["edits"][k]] for k in ("re_look", "cut") if v["edits"][k]}; t = choose_say(E, i, v["word"], norm(caps["words"][i]), pool); ids.append(i); draft[i], now[i], one[i] = norm(raw[i]), norm(caps["system"][i]), norm(caps["onepool"][i]); new[i] = t or now[i]; look += t == v["edits"]["re_look"]
                if new[i] != now[i]: out[f"{src}|{i}"] = dict(B0=draft[i], LCR=now[i], say=new[i])
        man = {i: coco.row(i) for i in ids}; m = {a: ev(c, draft, man, metric) for a, c in dict(B0=draft, LCR=now, onepool=one, say=new).items()}; U = {a: C.utility(x) for a, x in m.items()}; b = np.random.default_rng(415).integers(0, len(ids), (4000, len(ids))); ci = lambda d: f"{d.mean():+.3f} [{np.quantile(d[b].mean(1), .025):+.3f};{np.quantile(d[b].mean(1), .975):+.3f}]"
        print(split, src, len(ids), "doubted; changed against LCR", sum(new[i] != now[i] for i in ids), "Look's rewrite chosen", look)
        for a, x in m.items(): print(f"   {a:8s} CIDEr {x[:,0].mean():.3f} {ci(x[:,0]-m['LCR'][:,0])}  U per 100 doubted {U[a].mean():.0f} {ci(U[a]-U['LCR'])} CHAIR_i {100*x[:,2].sum()/x[:,1].sum():.2f} recall {100*x[:,5].sum()/x[:,4].sum():.1f}")
    cache.save_json(out, HERE / f"tmp/doubted_texts_{split}.json"); print(len(out), "captions for the judge")
if __name__ == "__main__": main(sys.argv[1])
