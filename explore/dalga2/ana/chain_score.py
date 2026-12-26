"""The plain chain with the witness on development pictures (protocol, "Hazır tanıklı düz zincir").   CPU
    python chain_score.py auto            U, CHAIR_i, CIDEr of all rows -> chain_auto.json
    python chain_score.py sheets | read   the blind round that decides: Flickr8k pictures that no fault round has shown"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "", "scripts")]
import witness_system as WS  # noqa: E402
from lcr import cache, claims, coco, data, metrics  # noqa: E402

norm = lambda t: " ".join(claims.words(t)); TAG, MOST, ARMS = "chain", 80, ("LCR", "T", "S", "R")


def rows(stems):
    S = {}
    for a, x in (("T", ""), ("S", "+lcr")):
        for s in stems:
            for r, c in WS.rows(s + x).items():
                S.setdefault({"T": {"draft": "B0", "chain": "T"}, "S": {"draft": "LCR", "chain": "S"}}[a].get(r, f"{a}@{r}"), {}).update(c)
    D = WS.merged("direct")
    if D and all(i in D for i in S["B0"]):
        S["direct"] = {i: norm(D[i]) for i in S["B0"]}
    return S


def auto():
    import exam as X
    coco.register(); R = {}; Q = WS.merged("doubt"); base = WS.load(WS.OUT / "items.json")
    print("doubted", {s: round(float(np.mean([Q[f"{i}|{t}"]["wrong"] > 0 for i, t in c.items()])), 3) for s, c in base.items()})
    C = rows(("cocodev0", "cocodev1")); R["coco"] = X.coco_scores(C)
    for a, r in R["coco"].items():
        print(f"{a:12s} U {r['U']} CHAIR_i {r['CHAIR_i']} recall {r['recall'][0]} CIDEr {r['CIDEr']} changed {r['changed']} removed {r['removed']} added {r['added']} | LCR minus this {r['LCR_U_minus_this']}")
    for s in ("validation", "validation-git"):
        S = rows((s,)); ref = {i: data.references(i) for i in S["B0"]}; R[s] = {a: dict(CIDEr=round(float(metrics.caption_scores(c, ref)["CIDEr"]), 4), changed=sum(c[i] != S["B0"][i] for i in c), words=round(float(np.mean([len(t.split()) for t in c.values()])), 2)) for a, c in S.items()}; print(s, R[s])
    S = rows(("validation",)); seen = [i for i in S["B0"] if S["T"][i] != S["LCR"][i]]; [print("  D:", S["B0"][i], "\n     L:", S["LCR"][i], "\n     T:", S["T"][i], "| S:", S["S"][i]) for i in seen[:: max(len(seen) // 25, 1)]]
    cache.save_json(R, HERE / "chain_auto.json")


def sheets():
    import shutil

    import exam_judge as E
    import judge_distinct as J
    import named
    import witness as W
    coco.register(); shown = {k["id"] for r in W.ROUNDS[:2] for k in json.loads((ROOT / f"output/judge/{r}/key.json").read_text())["items"]}; named.fetch = lambda ids: None; rng = np.random.default_rng(2612); T = {}; N = {}
    for s in ("validation", "validation-git"):
        S = rows((s,)); S["R"] = S["S@rewrite"]; q = sorted(i for i in S["B0"] if i not in shown and len({S[a][i] for a in ARMS}) > 1); pick = rng.permutation(len(q))[:MOST]; N[s] = dict(pictures=sum(i not in shown for i in S["B0"]), differ=len(q), judged=len(pick)); T[s] = {f"{s}|{q[j]}": {a: S[a][q[j]] for a in ARMS} for j in pick}
    cache.save_json(N, ROOT / "output/witness/chain_share.json"); print(N)
    for s, tag in (("validation", f"{TAG}_ours"), ("validation-git", f"{TAG}_git")):
        p = ROOT / f"output/witness/{tag}.json"; cache.save_json(T[s], p); J.make(tag, str(p), *ARMS); o = ROOT / "output/judge" / tag; v = o.with_name(f"{tag}_view"); shutil.copytree(o / "sheets", v / "sheets"); m = len(cache.load_json(o / "key.json")["items"]); (v / "JUDGE.md").write_text((E.HERE / "JUDGE.md").read_text().rstrip() + "\n\n" + E.RULES + E.SCORE_RULES.replace("LAST", str(m)))


def read():
    Z, R = {}, {}
    for s, tag in (("ours", f"{TAG}_ours"), ("git", f"{TAG}_git")):
        K, L = cache.load_json(ROOT / f"output/judge/{tag}/key.json")["items"], json.loads((ROOT / f"output/judge/{tag}_view/labels.json").read_text()); assert all(set(L[str(m + 1)]) == set(k["printed"]) for m, k in enumerate(K)); Z[s] = [(k["id"], {a: L[str(m + 1)][k["letters"][a]] for a in ARMS}) for m, k in enumerate(K)]
    Z["both"] = Z["ours"] + Z["git"]
    for name, z in Z.items():
        for a, b in (("T", "LCR"), ("S", "LCR"), ("R", "LCR"), ("R", "S"), ("T", "S")):
            z_ = [(i, q[a], q[b]) for i, q in z]; d = np.array([x["score"] - y["score"] for _, x, y in z_], float); _, g = np.unique([i for i, *_ in z_], return_inverse=True); w = np.random.default_rng(415).multinomial(g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), 5000)[:, g]; ab = [sum(q[k]["absent"] for q in z_) for k in (2, 1)]
            R[f"{name}: {a} - {b}"] = r = dict(n=len(d), better=int((d > 0).sum()), worse=int((d < 0).sum()), tie=int((d == 0).sum()), mean=round(float(d.mean()), 2), ci95=np.quantile(w @ d / np.maximum(w.sum(1), 1), [.025, .975]).round(2).tolist(), absent=ab); r["pass"] = bool(r["better"] >= 2 * r["worse"] and r["ci95"][0] > 0 and ab[1] <= ab[0]); print(name, a, "-", b, r)
    print("GATE T", R["both: T - LCR"]["pass"], "S", R["both: S - LCR"]["pass"], "R", R["both: R - LCR"]["pass"]); cache.save_json(R, HERE / "judged_chain.json")


if __name__ == "__main__":
    dict(auto=auto, sheets=sheets, read=read)[sys.argv[1]]()
