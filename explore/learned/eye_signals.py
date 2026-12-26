"""What the trained region eye adds where Check is weak: people, words outside our list, and another captioner. CPU, after region_probe.py apply. -> eye_signals.json

    python explore/learned/eye_signals.py
cocofit is used for fitting, out of fold; GIT, n1 and n2 on cocodev are read as in the gain rule (exploration, no decision).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(HERE.parent / "evidence"), str(ROOT), str(ROOT / "scripts")]
import gatekeeper as K  # noqa: E402
import law  # noqa: E402
from human_gate import coco_object  # noqa: E402
from probe_report import eyes  # noqa: E402
from wide_decide import auc_gap, oof  # noqa: E402
from lcr import cache, chair, coco  # noqa: E402

G, N, C = law.G, law.N, law.C


def shares(split):
    """{image: {COCO object: share of the draws}} for people (our own list) and for off-list words (offlist files)."""
    out = {}
    for s in law.shards(split):
        f = law.P / f"A_{s}_lcr4_cons100.json"; q = {i: sum(map(int, v["hits"].get("person", "0")[:50])) / 50 for i, v in cache.load_json(f).items()} if f.exists() else {i: v["sample"].get("person", 0.) for i, v in cache.load_json(N.DRAWS50 / f"A_{s}_lcr4_cons.json").items()}
        for i, v in q.items():
            out.setdefault(i, {})["person"] = v
        for i, v in cache.load_json(law.OUT / f"offlist_{s}.json").items():
            out.setdefault(i, {}).update({o: x["share"] for o, x in v.items()})
    return out


def main():
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); auc = lambda v, y: round(float(G.second.auc(v, y, np.ones(len(y)))), 4); R = {}; names, at, _, S, top = eyes("fit"); seen = lambda i, o, S=S, at=at: float(S["eye"][at[i]][:, names.index(o)].max())
    # words that no gate judges
    T, _, rows = N.gated("fit", metric); have = {(t["id"], coco_object(rows[t["id"]]["draft"], dict(cls=t["cls"]), metric)) for t in T}; Q, share = [], shares("fit")
    for i, r in rows.items():
        h = coco.row(i); truth = metric.ground_truth(h["objects"], h["captions"])
        for o in sorted(set(metric.mentions(r["draft"])) - {"orange"}):
            if (i, o) not in have:
                Q.append(dict(id=i, obj=o, right=o in truth, eye=seen(i, o), zero=float(top[at[i]][names.index(o)]), share=share.get(i, {}).get(o, np.nan)))
    for kind in ("person", "off"):
        q = [x for x in Q if (x["obj"] == "person") == (kind == "person") and not np.isnan(x["share"])]; y = np.array([x["right"] for x in q]); img = [x["id"] for x in q]; X = lambda *f: np.array([[x[k] for k in f] for x in q]); res = dict(claims=len(q), wrong=int((~y).sum()), eye=auc(X("eye")[:, 0], y), zero=auc(X("zero")[:, 0], y), share=auc(X("share")[:, 0], y)); P = {}
        for n, f in dict(zero_share=("zero", "share"), eye_share=("eye", "share"), both=("eye", "zero", "share")).items():
            P[n] = np.mean([oof(X(*f), y, img, s) for s in range(10)], 0); w = C.worst(q, P[n]); res[n] = dict(auroc=auc(P[n], y), doubted_wrong=int(sum(not y[j] for j in w.values())), doubted_right=int(sum(bool(y[j]) for j in w.values())))
        res["eye_share - zero_share"] = auc_gap(P["zero_share"], P["eye_share"], y, img, 1000); R[kind] = res; print(kind, res)
    # listed words: the gate with the eye, fitted on cocofit beam and read on other drafts of cocodev
    T, p, rows = law.fit_beam(metric, K.gate()); word = lambda t, rows: coco_object(rows[t["id"]]["draft"], dict(cls=t["cls"]), metric); y = np.array([t["right"] for t in T]); base = lambda T: np.array([[t["margin"], t["share"], np.nan_to_num(t["learned"])] for t in T]); A, B = base(T), np.array([seen(t["id"], word(t, rows)) for t in T]); g0, g1 = (G.fit(X, y, np.zeros(len(y), int), [0]) for X in (A, np.c_[A, B])); names2, at2, _, S2, _ = eyes("dev"); assert names2 == names; print("weights", np.round(g1["w"], 2))
    for src in law.SOURCES:
        T, _, rows = law.doubts(src, metric, K.gate()); y = np.array([t["right"] for t in T]); A = base(T); e = np.array([seen(t["id"], word(t, rows), S2, at2) for t in T]); q0, q1 = G.predict(g0, A), G.predict(g1, np.c_[A, e]); f = lambda q: [int(sum(not y[j] for j in C.worst(T, q).values())), int(sum(bool(y[j]) for j in C.worst(T, q).values()))]
        R[f"dev|{src}"] = dict(eye_alone=auc(e, y), today=auc(q0, y), with_eye=auc(q1, y), gap=auc_gap(q0, q1, y, [t["id"] for t in T], 1000), doubted_today=f(q0), doubted_with_eye=f(q1), expected_wrong=[round(float((1 - q0).sum()), 1), round(float((1 - q1).sum()), 1)], wrong=int((~y).sum())); print(src, R[f"dev|{src}"])
    cache.save_json(R, HERE / "eye_signals.json")


if __name__ == "__main__":
    main()
