from common import *
from collections import Counter
F = flat()
for part_ in ("all", "cal"):
    G = [f for f in F if part_ == "all" or f["part"] == "cal"]
    print(f"\n== {part_}: images {len({i for i in ids if part_=='all' or part[i]=='cal'})} nonperson claims {len(G)}")
    for k in ("thing", "clothing", "stuff", "TOTAL"):
        g = [f for f in G if k == "TOTAL" or f["kind"] == k]; w = [f for f in g if f["n"] == 0]
        a, aw = Counter(f["act"] for f in g), Counter(f["act"] for f in w)
        p = [f for f in g if f["p"] is not None and f["p"] < .5]
        print(f"{k:9s} n {len(g)} proxy-wrong {len(w)} ({100*len(w)/len(g):.1f}%) | S4 replace {a['replace']} (wrong {aw['replace']}) remove {a['remove']} (wrong {aw['remove']}) skip {a['skip']} (wrong {aw['skip']}) | trust P<.5 {len(p)} (wrong {sum(f['n']==0 for f in p)})")
G = [f for f in F if f["part"] == "cal" and f["p"] is not None and f["vqa"] is not None]
y = np.array([f["n"] > 0 for f in G])
print("AUROC on B_cal vs proxy, n", len(G))
for k in ("det", "p", "lp", "vg", "samp", "beam", "vqa", "itm"):
    s = np.array([f[k] for f in G], float); print(f"  {k:5s} {metrics.auroc(s[y], s[~y]):.3f}")
# reference noise: leave-one-annotator-out. How often is a class one human wrote unsupported by the other four?
for kind in ("thing", "clothing", "stuff"):
    n = u = 0
    for i in ids:
        for c, k in count[i].items():
            kk = "clothing" if c in CLOTH else KIND[c]
            if kk == kind: n += k; u += (k == 1)
    print(f"human caption claims unsupported by the other 4 references, {kind}: {100*u/n:.1f}% of {n}")
