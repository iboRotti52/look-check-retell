"""Wrong objects per caption, written from the blind sheets (AI judge: Claude, not human) before the key was opened; scored by view."""
import json
import numpy as np
from zoom import OUT
WRONG = {0: "11020", 3: "1010", 4: "011", 9: "10", 13: "110", 14: "21", 15: "110", 19: "111", 20: "11", 21: "10", 23: "101", 25: "10", 28: "0011", 30: "11111",
         37: "111", 39: "100", 40: "11", 41: "111", 42: "111", 45: "10", 48: "100", 49: "10", 50: "011", 53: "101", 54: "11", 56: "111", 58: "22", 59: "0100"}
K = json.load(open(OUT / "rewrite_key.json")); lab = {(x["id"], x["cls"]): x["label"] for x in json.load(open(OUT / "ai_labels.json"))}
N = {l: sum(d["label"] == l for d in json.load(open(OUT / "rewrite_1.2.json"))) for l in "WC"}; diff = {}
for n, d in enumerate(K):
    w = WRONG.get(n, "0" * len(d["caps"])); assert len(w) == len(d["caps"]), n
    base = next(int(w[k]) for k, (_, v) in enumerate(d["caps"]) if "draft" in v)
    for k, (_, v) in enumerate(d["caps"]):
        for x in v:
            if x != "draft": diff.setdefault((x, lab[d["id"], d["cls"]]), {})[d["id"], d["cls"]] = int(w[k]) - base
rng = np.random.default_rng(415)
for v in ("full", "look", "ctrl", "det"):
    for l in "WC":
        q = np.array(list(diff.get((v, l), {}).values()) + [0] * (N[l] - len(diff.get((v, l), {}))))
        b = q[rng.integers(0, len(q), (2000, len(q)))].mean(1)
        print(f"{v:5s} {'wrong' if l == 'W' else 'right'} claims {N[l]}: captions changed {len(diff.get((v, l), {}))}, wrong objects removed {-q[q < 0].sum()}, added {q[q > 0].sum()}, net per claim {q.mean():+.3f} [{np.quantile(b, .025):+.3f}, {np.quantile(b, .975):+.3f}]")
g = lambda v, l: np.array([diff.get((v, l), {}).get(k, 0) for k in [(x["id"], x["cls"]) for x in json.load(open(OUT / "rewrite_1.2.json")) if x["label"] == l]])
q = g("look", "W") - g("ctrl", "W"); b = q[rng.integers(0, len(q), (2000, len(q)))].mean(1); print("look - ctrl on wrong claims", q.mean().round(3), np.quantile(b, [.025, .975]).round(3))
q = g("look", "W") - g("det", "W"); b = q[rng.integers(0, len(q), (2000, len(q)))].mean(1); print("look - det on wrong claims", q.mean().round(3), np.quantile(b, [.025, .975]).round(3))
