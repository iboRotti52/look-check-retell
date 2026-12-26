"""Existing AI-judge and pilot labels only: how good is the reference proxy as a label? (AI labels are not human.)"""
import json, collections
A = json.load(open("explore/ceilings/audit_labels.json")); c = collections.defaultdict(collections.Counter)
for a in A: c[a["stratum"]][a["label"]] += 1
for s, v in c.items(): print(s, dict(v))
K = json.load(open("explore/ceilings/audit_key.json")); w = collections.defaultdict(float)
for k, a in zip(K, A):
    if a["label"] != "U": w[(k["n"] == 0, a["label"])] += k["N"] / k["m"]
pw, pr = w[True, "W"] / (w[True, "W"] + w[True, "C"]), w[False, "W"] / (w[False, "W"] + w[False, "C"])
print(f"judge says wrong: {100*pw:.0f}% of proxy-wrong, {100*pr:.0f}% of proxy-right; overall {100*(w[True,'W']+w[False,'W'])/sum(w.values()):.1f}%")
p = 3 / 37
print("cost-optimal lambda = P(right)/P(wrong): pilot 3/37 ->", round((1 - p) / p, 1), "| proxy 237/993 ->", round(756 / 237, 1), "| used 2.5")
