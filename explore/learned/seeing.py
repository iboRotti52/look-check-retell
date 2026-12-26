"""The seeing Check against today's gate (protocol, "Bakan göz"): listed words, people, words outside our list, other captioners. CPU, after tagger.py apply.

    python explore/learned/seeing.py fit | dev      # -> seeing.json; dev only after the decision on cocofit
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(HERE.parent / "evidence"), str(ROOT), str(ROOT / "scripts")]
import gatekeeper as K  # noqa: E402
import law  # noqa: E402
from human_gate import coco_object  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

G, C, D, SPLITS = law.G, law.C, config.CACHE / "learned", 10


def seen(split):
    """{(image, object): logit of "the object is in the image"}"""
    out = {}
    for s in law.shards(split):
        z = np.load(D / f"tag_{s}.npz"); out |= {(str(i), str(n)): float(v) for i, row in zip(z["ids"], z["logits"]) for n, v in zip(z["names"], row)}
    return out


def claims_of(split, src, metric, look, share):
    """Every COCO object that a draft names, "orange" apart: today's features where the word is on our list."""
    if split == "fit":
        T, p, rows = law.fit_beam(metric, K.gate()) if src == "beam" else law.doubts_fit(src, metric, K.gate())
    else:
        T, p, rows = law.doubts(src, metric, K.gate())
    out, have = [], set()
    for t, q in zip(T, p):
        o = coco_object(rows[t["id"]]["draft"], dict(cls=t["cls"]), metric); have.add((t["id"], o)); out.append(dict(id=t["id"], cls=t["cls"], obj=o, kind="listed", right=bool(t["right"]), p=float(q), margin=t["margin"], share=t["share"], learned=float(np.nan_to_num(t["learned"])), see=look[t["id"], o]))
    for i, r in rows.items():
        h = coco.row(i); truth = metric.ground_truth(h["objects"], h["captions"])
        for o in sorted(set(metric.mentions(r["draft"])) - {"orange"}):
            if (i, o) not in have:
                out.append(dict(id=i, cls=None, obj=o, kind="person" if o == "person" else "off", right=o in truth, p=1., share=share.get(i, {}).get(o, np.nan), see=look[i, o]))
    return out, rows


def counts(T, p):
    w = C.worst(T, p); return [int(sum(not T[j]["right"] for j in w.values())), int(sum(T[j]["right"] for j in w.values()))]


def main(split):
    from eye_signals import shares
    from wide_decide import auc_gap, oof
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); look, share, R = seen(split), shares(split), {}; auc = lambda v, y: round(float(G.second.auc(np.asarray(v, float), y, np.ones(len(y)))), 4)
    for src in ("beam", "n1", "n2") if split == "fit" else law.SOURCES:
        Q, _ = claims_of(split, src, metric, look, share); res = {}
        for kind in ("listed", "person", "off"):
            T = [t for t in Q if t["kind"] == kind]; y = np.array([t["right"] for t in T]); img = [t["id"] for t in T]; v = np.array([t["see"] for t in T]); res[kind] = r = dict(claims=len(T), wrong=int((~y).sum()), see=auc(v, y)); has = np.array([not np.isnan(t["share"]) for t in T]); r["share"] = auc(np.array([t["share"] for t in T])[has], y[has])
            if kind == "listed":
                r["today"] = auc([t["p"] for t in T], y); r["doubted_today"] = counts(T, np.array([t["p"] for t in T])); X0 = np.array([[t[f] for f in ("margin", "share", "learned")] for t in T])
                if (split, src) == ("fit", "beam"):
                    a = np.mean([oof(X0, y, img, s) for s in range(SPLITS)], 0)
                    for name, X in {"see": v[:, None], "today + see": np.c_[X0, v], "margin + share + see": np.c_[X0[:, :2], v]}.items():
                        b = np.mean([oof(X, y, img, s) for s in range(SPLITS)], 0); r[name] = dict(auroc=auc(b, y), gap=auc_gap(a, b, y, img, 1000), doubted=counts(T, b))
            elif (split, src) == ("fit", "beam"):
                X = np.array([[t["see"]] for t in T]); b = np.mean([oof(X, y, img, s) for s in range(SPLITS)], 0); r["doubted by see alone"] = counts(T, b)
        R[src] = res; print(src); [print("  ", k, v) for k, v in res.items()]
    Q, _ = claims_of(split, "beam", metric, look, share); low = sorted((t for t in Q if t["right"] and t["see"] < -2), key=lambda t: t["see"])[:15]; high = sorted((t for t in Q if not t["right"]), key=lambda t: -t["see"])[:25]
    print("right words the eye does not see:", [(t["obj"], round(t["see"], 1)) for t in low]); print("wrong words the eye sees:", [(t["obj"], round(t["see"], 1)) for t in high]); dst = HERE / "seeing.json"; cache.save_json((cache.load_json(dst) if dst.exists() else {}) | {split: R}, dst)


if __name__ == "__main__":
    main(sys.argv[1])
