"""Score the blind audit. Labels were written from the sheets before the key was opened; one judge (Claude), not human."""
from common import *
W = "2 7 9 13 15 16 20 32 36 51 56 63 70 74 86 89 95 102 105 108 113 115 116 129 139 143 145 155 160"
U = "3 4 8 12 17 19 24 28 31 40 57 58 68 73 75 91 101 112 122 128 135 147 150 154 167"
W, U = set(map(int, W.split())), set(map(int, U.split())); U.discard(68)
K = json.load(open(H / "audit_key.json"))
for n, k in enumerate(K): k.update(y="W" if n in W else "U" if n in U else "C", w=k["N"] / k["m"])
json.dump([dict(n=n, id=k["id"], cls=k["cls"], label=k["y"], stratum=k["stratum"]) for n, k in enumerate(K)], open(H / "audit_labels.json", "w"), indent=0)
def wt(f, dec=True): return sum(k["w"] for k in K if f(k) and (not dec or k["y"] != "U"))
for s in sorted({k["stratum"] for k in K}):
    g = [k for k in K if k["stratum"] == s]; c = {y: sum(k["y"] == y for k in g) for y in "WUC"}
    lo, hi = metrics.wilson(c["W"], c["W"] + c["C"])
    print(f"{s:24s} pool {g[0]['N']} wrong {c['W']} unclear {c['U']} correct {c['C']} | rate {c['W']/(c['W']+c['C']):.2f} [{lo:.2f},{hi:.2f}]")
# stratum-weighted estimates; 'unclear' dropped inside each stratum; stratified bootstrap
S = {s: [k for k in K if k["stratum"] == s and k["y"] != "U"] for s in {k["stratum"] for k in K}}
def est(S):
    A = [(k, k["N"] / len(g)) for g in S.values() for k in g]
    s = lambda f: sum(w for k, w in A if f(k)); wr = lambda k: k["y"] == "W"
    acted = lambda k: k["stratum"] == "s4_acted"; dis = lambda k: k["p"] is not None and k["p"] < .5
    o = {"true error rate": s(wr) / s(lambda k: 1), "proxy precision": s(lambda k: wr(k) and not k["n"]) / s(lambda k: not k["n"]),
         "S4 precision": s(lambda k: wr(k) and acted(k)) / s(acted), "S4 recall": s(lambda k: wr(k) and acted(k)) / s(wr),
         "LCR-A (S4 and P<.5) precision": s(lambda k: wr(k) and acted(k) and dis(k)) / s(lambda k: acted(k) and dis(k)),
         "LCR-A recall": s(lambda k: wr(k) and acted(k) and dis(k)) / s(wr),
         "P<.5 precision": s(lambda k: wr(k) and dis(k)) / s(dis), "P<.5 recall": s(lambda k: wr(k) and dis(k)) / s(wr)}
    for kind in ("thing", "clothing", "stuff"): o["error rate " + kind] = s(lambda k: wr(k) and k["kind"] == kind) / max(s(lambda k: k["kind"] == kind), 1e-9)
    for f in ("det", "p", "lp", "samp", "vqa", "itm"):
        a = [(k[f], w, wr(k)) for k, w in A if k[f] is not None]
        P_, N_ = [x for x in a if x[2]], [x for x in a if not x[2]]
        num = sum(u[1] * v[1] * ((u[0] < v[0]) + .5 * (u[0] == v[0])) for u in P_ for v in N_)
        o["AUROC " + f] = num / (sum(u[1] for u in P_) * sum(v[1] for v in N_))
    return o
o = est(S); rng = np.random.default_rng(0)
B = [est({s: [g[j] for j in rng.integers(0, len(g), len(g))] for s, g in S.items()}) for _ in range(400)]
for k in o: print(f"{k:34s} {o[k]:.3f}  95% [{np.nanquantile([b[k] for b in B], .025):.3f}, {np.nanquantile([b[k] for b in B], .975):.3f}]")
