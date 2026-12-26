"""Decision on the second claim stream (protocol, "Kapsam"). CPU -> offlist_gate.json; gate_off.json if adopted.

    python explore/combined/offlist_gate.py
Centres: the mean detector score of a word over cocofit images whose draft does not say it (offlist.py), no labels.
"""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import compare as C  # noqa: E402
import final_gate as G  # noqa: E402
from lcr import cache, chair, coco, config, naming  # noqa: E402

P, SETS = config.CACHE / "pipeline", dict(fit=[f"cocofit{k}" for k in range(3)], dev=["cocodev0", "cocodev1"], git=["cocodev0-git", "cocodev1-git"])


def centres():
    """From offlist.py's background images. A word that is missing there has no centre and is never doubted."""
    import offlist as O
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); z = np.load(O.OUT); at = {i: k for k, i in enumerate(z["ids"])}; said = {}
    for t in O.claims_off(metric):
        said.setdefault(t["obj"], set()).add(at[t["id"]])
    back = [at[i] for i in z["background"]]; return {n: float(z["res"][[k for k in back if k not in said.get(n, ())], j].mean()) for j, n in enumerate(z["names"])}


def load(splits, centre, metric=None):
    """Claims of the stream; `right` only when a metric is given."""
    T = []
    for s in splits:
        for i, q in cache.load_json(HERE / "out" / f"offlist_{s}.json").items():
            truth = metric.ground_truth(coco.row(i)["objects"], coco.row(i)["captions"]) if metric else ()
            T += [dict(v, id=i, obj=o, margin=v["score"] - centre[o], **(dict(right=o in truth) if metric else {})) for o, v in q.items() if o in centre]
    return T


def edit(draft, obj, t, metric, tag="re_look"):
    """The rewrite if the doubted object left it and it is sound, else the cut, else the draft: compare.cascade by the metric's words."""
    for x in (t.get(tag), t.get("cut")):
        if x and C.words(x) != C.words(draft) and obj not in metric.mentions(x) and not C.broken(x, draft):
            return C.words(x)
    return draft


def doubts():
    """{split: (claims, {image: index of the doubted claim}, drafts)}; out-of-fold on cocofit, exactly as in main()."""
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); mu = centres(); X = lambda T: np.array([[t["margin"], t["share"]] for t in T], float); F = load(SETS["fit"], mu, metric); y = np.array([t["right"] for t in F]); ids, img = np.unique([t["id"] for t in F], return_inverse=True); p = np.zeros((20, len(y)))
    for s in range(20):
        fold = np.random.default_rng(415 + s).integers(0, 5, len(ids))[img]
        for g in range(5):
            m = fold != g; p[s, ~m] = G.predict(G.fit(X(F)[m], y[m], np.zeros(m.sum(), int), [0]), X(F)[~m])
    gate, out = G.fit(X(F), y, np.zeros(len(y), int), [0]), {}
    for split, names in SETS.items():
        T = F if split == "fit" else load(names, mu, metric); q = p.mean(0) if split == "fit" else G.predict(gate, X(T)); out[split] = (T, C.worst(T, q), {r["id"]: r["draft"] for s in names for r in cache.load_json(P / f"A_{s}_lcr4.json")})
    return out, metric


def main():
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = runpy.run_path(str(config.ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair"); mu = centres(); R = {}
    X = lambda T: np.array([[t["margin"], t["share"]] for t in T], float); F = load(SETS["fit"], mu, metric); y = np.array([t["right"] for t in F]); ids, img = np.unique([t["id"] for t in F], return_inverse=True); p = np.zeros((20, len(y)))
    for s in range(20):
        fold = np.random.default_rng(415 + s).integers(0, 5, len(ids))[img]
        for g in range(5):
            m = fold != g; p[s, ~m] = G.predict(G.fit(X(F)[m], y[m], np.zeros(m.sum(), int), [0]), X(F)[~m])
    flag = p < .5; R["flags"] = dict(claims=len(y), wrong=int((~y).sum()), caught=float((flag & ~y).sum(1).mean()), false=float((flag & y).sum(1).mean()), auroc=float(G.second.auc(p.mean(0), y, np.ones(len(y))))); print("cocofit", R["flags"])
    gate = dict(G.fit(X(F), y, np.zeros(len(y), int), [0]), features=["margin", "share"], samples=50, centre=mu, name="off-list", fitted_on="cocofit, human object labels"); print("weights", np.round(gate["w"], 2))
    for split, names in SETS.items():
        T = F if split == "fit" else load(names, mu, metric); q = p.mean(0) if split == "fit" else G.predict(gate, X(T)); drafts = {r["id"]: r["draft"] for s in names for r in cache.load_json(P / f"A_{s}_lcr4.json")}; man = {i: coco.row(i) for i in drafts}; todo = C.worst(T, q)
        for tag in ("re_look", "re_ctrl"):
            cap = drafts | {i: edit(drafts[i], T[j]["obj"], T[j], metric, tag) for i, j in todo.items()}; m = ev["score_captions"](cap, drafts, man, metric); u = C.utility(m); s = m.sum(0); w = np.random.default_rng(415).multinomial(len(u), np.full(len(u), 1 / len(u)), 2000) / len(u)
            R[f"{split}/{tag}"] = dict(U=float(u.mean()), ci95=np.quantile(w @ u, [.025, .975]).round(3).tolist(), doubted=len(todo), doubted_wrong=int(sum(not T[j]["right"] for j in todo.values())), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])], CHAIR_i=float(100 * s[2] / s[1])); print(split, tag, R[f"{split}/{tag}"])
            if tag == "re_look":
                for i, j in todo.items():
                    print(f"   {'R' if T[j]['right'] else 'W'} {T[j]['obj']:13s} {drafts[i]} => {cap[i]}")
    rest = (2000 * R["dev/re_look"]["U"] + 2000 * R["git/re_look"]["U"]) / 4000; R["adopted"] = R["fit/re_look"]["U"] > 0 and rest >= 0; R["dev+git U"] = rest; print("dev+git", round(rest, 3), "adopted:", R["adopted"]); cache.save_json(R, HERE / "offlist_gate.json")
    if R["adopted"]:
        cache.save_json(gate, HERE / "gate_off.json")


if __name__ == "__main__":
    main()
