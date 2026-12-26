"""Where are the wrong words, and which signals separate them? Existing AI-judged claims only (explore/ceilings; one judge, not human). CPU, descriptive."""
import json
import numpy as np
K = json.load(open("explore/ceilings/audit_key.json")); L = json.load(open("explore/ceilings/audit_labels.json"))
R = []
for k, l in zip(K, L):
    b = k["box"]
    if l["label"] == "U" or k["det"] is None or not b:
        continue
    R.append(dict(k, bad=l["label"] == "W", area=(b[2] - b[0]) * (b[3] - b[1])))
cnt = {}
for k in R: cnt[k["stratum"]] = cnt.get(k["stratum"], 0) + 1
for k in R: k["w"] = k["N"] / cnt[k["stratum"]]                 # stratified sample -> population weights
rng = np.random.default_rng(415)
def rate(s): return sum(k["w"] * k["bad"] for k in s) / sum(k["w"] for k in s)
def boot(f, n=1000):
    S = {}
    for k in R: S.setdefault(k["stratum"], []).append(k)
    v = [f([g[j] for g in S.values() for j in rng.integers(0, len(g), len(g))]) for _ in range(n)]
    return np.nanquantile(v, [.025, .975]).round(3)
print("population-weighted share of wrong words, thing + clothing only, by the size of Look's box")
E = [k for k in R if k["kind"] != "stuff"]
for lo, hi in ((0, .03), (.03, .1), (.1, .3), (.3, 1.01)):
    f = lambda s: rate(t) if (t := [k for k in s if k["kind"] != "stuff" and lo <= k["area"] < hi]) else np.nan
    g = [k for k in E if lo <= k["area"] < hi]
    print(f"  area {lo:.2f}-{hi:.2f}: {f(R):.3f} {boot(f)}  ({sum(k['bad'] for k in g)} wrong of {len(g)} judged)")
print("stuff:", rate([k for k in R if k["kind"] == "stuff"]), sum(k["kind"] == "stuff" for k in R))
def auc(s, f):
    a = [(f(k), k["w"]) for k in s if k["bad"]]; b = [(f(k), k["w"]) for k in s if not k["bad"]]
    return sum(u * v * ((x < y) + .5 * (x == y)) for x, u in a for y, v in b) / (sum(u for _, u in a) * sum(v for _, v in b))
sig = dict(detector=lambda k: k["det"], sample_share=lambda k: k["samp"], word_logprob=lambda k: k["lp"], vqa=lambda k: k["vqa"], log_area=lambda k: np.log(k["area"] + 1e-4))
print("AUROC wrong (low) vs right (high), thing + clothing")
for n, f in sig.items():
    h = lambda s: auc([k for k in s if k["kind"] != "stuff"], f)
    print(f"  {n:13s} {h(R):.3f} {boot(h, 400)}   kept claims only {auc([k for k in E if k['act'] not in ('replace', 'remove')], f):.3f}")
