"""Amendment 2: marks written from the blind sheets before the key was opened (AI judge: Claude, not human), scored by arm.
One group per caption a, b, c...: R wrong object removed, A wrong object added, L right object lost (a right renaming is not a loss),
X a part nobody doubted changed, B false statement or broken sentence that the draft did not have. '-' nothing."""
import json
import numpy as np
from zoom import OUT
M = """0 ALLLXB L|1 R R|2 L|3 L|4 RX R|5 L|6 L|7 R|8 L|9 R R R|10 L|11 L|12 LLX|13 L|14 L ALB -|15 R|16 L|17 L|18 L|19 L|20 R|21 L|22 L|23 R|24 R RA|25 L|26 -|27 RRX RA R
28 R|29 L L|30 R RLX R|31 L|32 RA R|33 X - L|34 L|35 L L|36 L|37 R|38 -|39 RLX R|40 L|41 L|42 RXBL R R|43 RA R R|44 -|45 L|46 R R R|47 X L|48 R|49 L|50 R R|51 L|52 -|53 - L
54 R R|55 B ALB|56 R RXBL|57 R|58 R RXL|59 - L|60 -|61 R R|62 -|63 L|64 L|65 - - L|66 L|67 L|68 L|69 RA R|70 -|71 R|72 - L LX|73 LX|74 L|75 RAXL R RA|76 R RA RLX R|77 R|78 L|79 R R"""
marks = {int(q.split()[0]): q.split()[1:] for line in M.splitlines() for q in line.split("|")}
K = json.load(open(OUT / "in_key.json")); D = json.load(open(OUT / "pilot_in.json")); ARMS = ("cut", "re_look", "in_look", "in_ctrl", "in_det")
V = {(d["id"], d["cls"]): {a: np.zeros(6) for a in ARMS} for d in D}                       # R A L X B changed
for n, k in enumerate(K):
    assert len(marks[n]) == len(k["caps"]), n
    for m, (_, arms) in zip(marks[n], k["caps"]):
        for a in arms:
            V[k["id"], k["cls"]][a] = np.array([m.count("R"), m.count("A"), m.count("L"), m.count("X"), m.count("B"), 1.])
lab = {(x["id"], x["cls"]): x["label"] for x in json.load(open(OUT / "ai_labels.json"))}
sets = {"judged wrong": [k for k in V if lab.get(k) == "W"], "judged right": [k for k in V if lab.get(k) == "C"], "fresh, doubted by the gate": [k for k in V if k not in lab]}
img = lambda ks: np.unique([k[0] for k in ks], return_inverse=True)[1]


def ci(x, g):
    rng = np.random.default_rng(415); n = g.max() + 1; v = []
    for _ in range(2000):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[g]; v.append((w * x).sum() / max(w.sum(), 1))
    return f"{x.mean():+.3f} [{np.quantile(v, .025):+.3f}, {np.quantile(v, .975):+.3f}]"


for name, ks in {**sets, "all": list(V)}.items():
    g = img(ks); T = {a: np.array([V[k][a] for k in ks]) for a in ARMS}; print(f"\n{name}: {len(ks)} claims")
    for a in ARMS:
        r, ad, l, x, b, c = T[a].sum(0).astype(int); print(f"  {a:8s} changed {c:3d}  wrong removed {r:2d} added {ad}  right lost {l:2d}  unrelated change {x:2d}  false/broken {b}")
    net = {a: T[a][:, 0] - T[a][:, 1] for a in ARMS}; bad = {a: (T[a][:, 3] + T[a][:, 4] > 0).astype(float) for a in ARMS}
    for a, b in (("in_look", "re_look"), ("in_look", "cut"), ("in_look", "in_ctrl"), ("in_look", "in_det")):
        print(f"  {a} - {b}: net wrong removed {ci(net[a] - net[b], g)}  right lost {ci(T[a][:, 2] - T[b][:, 2], g)}  unclean {ci(bad[a] - bad[b], g)}")
rep = {a: sum(d["final"][a] != d["final"]["cut"] for d in D) for a in ARMS[1:]}; print("\ncaptions that are not simply the cut (or draft):", rep)
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        for n, k in enumerate(K):
            for m, (t, arms) in zip(marks[n], k["caps"]):
                if "in_look" in arms and "cut" not in arms: print(n, k["set"], m, "|", k["draft"], "=>", t, arms)
