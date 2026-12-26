"""Where is the value lost: Check or Retell? The real gate against a perfect one, same small edits, without the retelling step (protocol, "Halka ayrıştırması"). CPU -> ladder.json

    python explore/combined/ladder.py [--split dev|git|test]      # test: after the freeze and `run_final2.sh coco`; gate_clean.json as frozen
"""
import argparse
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import compare as C  # noqa: E402
import final_gate as G  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

STEPS = {"cut": ("cut",), "untrained": ("re_look", "cut"), "CEM+": ("plus_look", "cut")}


def names(split):
    part = dict(git="dev").get(split, split); return [f"{coco.PREFIX[part]}{k}" + "-git" * (split == "git") for k in range(coco.SHARDS[part])]


def claims_and_p(split):
    """Fit images: out-of-fold belief. Test: the frozen clean gate."""
    if split != "fit":
        config.require_frozen(*names(split)); import dev as V; gate = cache.load_json(HERE / "gate_clean.json"); coco.register(); T = []
        for s in names(split):
            js = lambda n: cache.load_json(G.P / f"A_{s}_lcr4{n}.json"); rows = js(""); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt")
            truth = {r["id"]: metric.ground_truth(coco.row(r["id"])["objects"], coco.row(r["id"])["captions"]) for r in rows}
            T += V.claims_of(rows, js("_capsig"), {i: v["sample"] for i, v in js("_cons").items()}, {}, truth, metric)
        return T, G.predict(gate, np.array([[t[f] for f in gate["features"]] for t in T], float))
    G.SOURCES = ("",); T = G.load(); y = np.array([t["right"] for t in T]); X = np.array([[t[f] for f in G.BASE] for t in T], float)
    ids, img = np.unique([t["id"] for t in T], return_inverse=True); fold, p = np.random.default_rng(415).integers(0, 5, len(ids))[img], np.zeros(len(y))
    for g in range(5):
        m = fold != g; p[~m] = G.predict(G.fit(X[m], y[m], np.zeros(m.sum(), int), [0]), X[~m])
    return T, p


def main(split="fit"):
    T, p = claims_and_p(split); y = np.array([t["right"] for t in T]); drafts, texts = {}, {}
    for name in names(split):
        drafts.update({r["id"]: r["draft"] for r in cache.load_json(G.P / f"A_{name}_lcr4.json")})
        for f, get in ((C.E / "zoom" / "out" / f"zoom_{name}.json", lambda v: v["text"]), (HERE / "out" / f"zoomed_{name}.json", lambda v: v), (HERE / "out" / f"matched_{name}.json", lambda v: v)):
            for i, q in (cache.load_json(f) if f.exists() else {}).items():
                for c, v in q.items():
                    texts.setdefault((i, c), {}).update(get(v))
    ev = runpy.run_path(str(config.ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair"); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt")
    man = {i: coco.row(i) for i in drafts}; N = len(drafts); W = np.random.default_rng(415).multinomial(N, np.full(N, 1 / N), 2000) / N; U, keep = {}, []; R = dict(split=split, ceiling=100 * int((~y).sum()) / N)
    perfect = np.where(y, 1., p / 2)                                       # wrong claims only, most doubted first
    for gate, q in (("real", p), ("perfect", perfect)):
        todo = C.worst(T, q)
        for name, steps in STEPS.items():
            cap = dict(drafts); cap.update({i: C.cascade(drafts[i], T[j]["cls"], texts[i, T[j]["cls"]], steps) for i, j in todo.items()})
            m = ev["score_captions"](cap, drafts, man, metric); u = U[gate, name] = C.utility(m); s = m.sum(0); hit = [i for i, j in todo.items() if not y[j]]; order = {i: n for n, i in enumerate(drafts)}
            ok = np.array([m[order[i], 7] > 0 and m[order[i], 9] == 0 for i in hit])
            R[f"{gate}/{name}"] = dict(U=float(u.mean()), ci95=np.quantile(W @ u, [.025, .975]).round(2).tolist(), edits=len(todo), wrong_claims=len(hit), repaired=int(ok.sum()), repaired_strict=int((ok & np.array([m[order[i], 8] == 0 for i in hit], bool)).sum()), unchanged=int(sum(cap[i] == drafts[i] for i in hit)),
                                       removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])], CHAIR_i=float(100 * s[2] / s[1]))
            print(gate, name, R[f"{gate}/{name}"])
            if gate == "perfect":
                keep.append({i: cap[i] for i in hit})
            if gate == "perfect" and name == "CEM+":
                bad = [(T[todo[i]]["cls"], drafts[i], cap[i]) for i, o in zip(hit, ok) if not o]
    for gate in ("real", "perfect"):
        d = U[gate, "CEM+"] - U[gate, "untrained"]; R[f"{gate}: CEM+ - untrained"] = [float(d.mean()), *np.quantile(W @ d, [.025, .975]).round(2).tolist()]; print(gate, "CEM+ - untrained", R[f"{gate}: CEM+ - untrained"])
    print("ceiling", R["ceiling"]); print("\nPERFECT GATE, NOT REPAIRED:"); [print(f"  {c:9s}| {a} => {b}") for c, a, b in bad]
    cache.save_json(R, config.RESULTS / "lcr_ladder_test.json" if split == "test" else HERE / f"ladder{dict(fit='').get(split, '_' + split)}.json")
    cache.save_json({i: dict(cls=T[C.worst(T, perfect)[i]]["cls"], draft=drafts[i], untrained=keep[1][i], cem=keep[2][i]) for i in keep[2]}, HERE / "out" / f"ladder_{split}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", choices=["fit", "dev", "git", "test"], default="fit"); main(ap.parse_args().split)
