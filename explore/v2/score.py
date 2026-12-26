"""Version two against the plain chain T on development pictures.   CPU
    python explore/v2/score.py auto              COCO: U, CHAIR_i, CIDEr; Flickr8k: CIDEr -> auto.json
    python explore/v2/score.py sheets ROUND ARMS.. | read ROUND     the blind rounds that decide"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), *(str(ROOT / d) for d in ("explore/learned", "explore/combined", "explore/dalga2/ana", "scripts", ""))]
import infill as I  # noqa: E402
from lcr import cache, claims, coco, data, metrics  # noqa: E402

norm = lambda t: " ".join(claims.words(t)); COCO, MOST = ("cocodev0", "cocodev1"), 100


def ready(names):
    """Only sets whose doubted captions have all been through the gap repair."""
    I0, Q, V = I.S.load(I.S.OUT / "items.json"), I.S.merged("doubt"), {k for f in I.OUT.glob("infill_*.json") for k in json.loads(f.read_text())}; out = [n for n in names if all(f"{i}|{t}" in V for i, t in I0[n].items() if Q[f"{i}|{t}"]["wrong"] > 0)]; print("ready:", out, "of", list(names)); return out


def rows(names):
    S, L = {}, I.S.load(I.S.OUT / "items.json")
    for n in names:
        for r, c in I.rows(n).items():
            S.setdefault({"chain": "T"}.get(r, r), {}).update(c)
        S.setdefault("B0", {}).update(L[n]); S.setdefault("LCR", {}).update(L[n + "+lcr"]); S.setdefault("rewrite", {}).update(I.S.rows(n)["rewrite"])
    import taught
    for d in sorted((ROOT / "output/witness").glob("chain_*")):                 # a taught captioner with the whole chain; GIT has no taught version
        if (d / "believe_0.json").exists() and not any("-git" in n for n in names):
            taught.use(d.name[6:])
            for n in names:
                for r, c in I.rows(n).items():
                    if r in ("chain", "infill", "union"):
                        S.setdefault(f"{d.name[6:]}:{'T' if r == 'chain' else r}", {}).update(c)
            taught.use("")
    for f in sorted(I.OUT.glob("draft_*.json")):
        d = json.loads(f.read_text())
        if all(i in d for i in S["B0"]):
            S[f"draft:{f.stem[6:]}"] = {i: norm(d[i]) for i in S["B0"]}
    return {a: c for a, c in S.items() if len(c) == len(S["B0"])}


def auto():
    import exam as X
    coco.register(); S = rows(ready(COCO)); c = X.coco_scores(S); R = dict(coco={a: {k: r[k] for k in ("U", "CHAIR_i", "recall", "CIDEr", "changed", "removed", "added")} for a, r in c.items()}); [print(f"{a:14s}", r) for a, r in R["coco"].items()]
    from compare import utility
    from lcr import chair
    M = {i: coco.row(i) for i in S["B0"]}; ev = X.runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair")["score_captions"]; m = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); u = {a: utility(ev(S[a], S["B0"], M, m)) for a in S if a in ("T", "infill", "only", "union", "rewrite", "infill+", "only+")}; w = np.random.default_rng(415).multinomial(len(M), np.full(len(M), 1 / len(M)), 5000) / len(M)
    for a in [x for x in u if x not in ("T", "rewrite")]:
        d = u[a] - u["T"]; R[f"U: {a} - T"] = [round(float(d.mean()), 2), *np.quantile(w @ d, [.025, .975]).round(2).tolist()]; print(f"U: {a} - T", R[f"U: {a} - T"])
    for s in ready(("validation", "validation-git")):
        S = rows((s,)); ref = {i: data.references(i) for i in S["B0"]}; R[s] = {a: round(float(metrics.caption_scores(t, ref)["CIDEr"]), 4) for a, t in S.items()}; print(s, R[s])
    S = rows(("validation",)); d = [i for i in S["B0"] if S["only"][i] != S["B0"][i]]; [print("  B0", S["B0"][i], "\n    T ", S["T"][i], "\n    v2", S["infill"][i]) for i in d[:: max(len(d) // 22, 1)]]; cache.save_json(R, HERE / "auto.json")


def sheets(rnd="v2", *arms):
    """rnd names the round; the first leaves out the pictures of every earlier round, a later one those of the v2 rounds before it."""
    import exam_judge as E
    import judge_distinct as J
    import named
    import witness as W
    arms = arms or ("T", "infill", "infill+", "rewrite"); coco.register(); named.fetch = lambda ids: None; first = [f.name for f in (ROOT / "output/judge").glob("final_v2*_*") if (f / "key.json").exists() and not f.name.startswith(f"final_{rnd}_")]; seen = {k["id"] for t in ([*W.ROUNDS[:2], "chain_ours", "chain_git"] if rnd == "v2" else first) for k in json.loads((ROOT / f"output/judge/{t}/key.json").read_text())["items"]}; rng = np.random.default_rng(2712)
    for s, tag in (("validation", f"{rnd}_ours"), ("validation-git", f"{rnd}_git")):
        if not ready((s,)):
            continue
        S = rows((s,)); q = sorted(i for i in S["B0"] if i not in seen and len({S[a][i] for a in arms}) > 1); pick = rng.permutation(len(q))[:MOST]; p = I.OUT / f"judge_{tag}.json"; cache.save_json({f"{s}|{q[j]}": {a: S[a][q[j]] for a in arms} for j in pick}, p); J.make(f"final_{tag}", str(p), *arms); o = ROOT / f"output/judge/final_{tag}"; v = o.with_name(f"final_{tag}_view"); shutil.copytree(o / "sheets", v / "sheets"); m = len(cache.load_json(o / "key.json")["items"]); (v / "JUDGE.md").write_text((E.HERE / "JUDGE.md").read_text().rstrip() + "\n\n" + E.RULES + E.SCORE_RULES.replace("LAST", str(m))); print(tag, "pictures left", sum(i not in seen for i in S["B0"]), "differ", len(q), "judged", m)


def read(rnd="v2"):
    Z = {}
    for s in ("ours", "git"):
        if not (ROOT / f"output/judge/final_{rnd}_{s}/key.json").exists():
            continue
        K, L = cache.load_json(ROOT / f"output/judge/final_{rnd}_{s}/key.json")["items"], json.loads((ROOT / f"output/judge/final_{rnd}_{s}_view/labels.json").read_text()); assert all(set(L[str(m + 1)]) == set(k["printed"]) for m, k in enumerate(K)); Z[s] = [(k["id"], {a: L[str(m + 1)][x] for a, x in k["letters"].items()}, k) for m, k in enumerate(K)]
    Z["both"] = [q for z in list(Z.values()) for q in z]; arms = [a for a in next(iter(Z.values()))[0][1]]; R = {}
    for name, z in Z.items():
        for a in arms:
            if a == "T":
                continue
            m = [q for q in z if q[2][a] != q[2]["T"]]; d = np.array([q[1][a]["score"] - q[1]["T"]["score"] for q in m], float); _, g = np.unique([q[0] for q in m], return_inverse=True); w = np.random.default_rng(415).multinomial(g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), 5000)[:, g]; ab = [sum(q[1][x]["absent"] for q in m) for x in ("T", a)]
            R[f"{name}: {a} - T"] = r = dict(n=len(d), better=int((d > 0).sum()), worse=int((d < 0).sum()), tie=int((d == 0).sum()), mean=round(float(d.mean()), 2), ci95=np.quantile(w @ d / np.maximum(w.sum(1), 1), [.025, .975]).round(2).tolist(), absent=ab); r["pass"] = bool(r["better"] >= 1.5 * r["worse"] and r["ci95"][0] > 0 and ab[1] <= ab[0]); print(name, a, r)
    cache.save_json(R, HERE / f"judged_{rnd}.json")


if __name__ == "__main__":
    dict(auto=auto, sheets=sheets, read=read)[sys.argv[1]](*sys.argv[2:])
