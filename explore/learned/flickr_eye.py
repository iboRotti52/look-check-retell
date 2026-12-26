"""Check trained on nothing but Flickr8k's own training captions (protocol, "Check yalnız Flickr8k ile eğitilirse").

    python explore/learned/flickr_eye.py train        # GPU, about 10 min -> curve/flickr_<split>.npz
    python explore/learned/flickr_eye.py system       # GPU -> curve/out_flickr/sys_<stem>.json for cocodev and Flickr8k validation
    python explore/learned/flickr_eye.py score        # CPU -> flickr_eye.json, texts for the blind judge
"""
import sys

import numpy as np

import eye_curve as C
import tagger as T
from lcr import cache, chair, coco, config, data

STORE, STEMS = C.STORE, ("cocodev0", "cocodev1", "validation", "validation-git"); SPLITS = (*C.SPLITS, "validation", "B")


def halves():
    """(training images, 500 calibration images of half B)"""
    B = data.ids("B"); k = np.random.default_rng(415).permutation(len(B)); return data.ids("A") + [B[i] for i in sorted(k[500:])], [B[i] for i in sorted(k[:500])]


def named(metric, i):
    return {o for t in data.references(i) for o in metric.mentions(t)}


def train(metric):
    import claim_features
    cls, (fit, _) = T.names(metric), halves(); held = data.ids("validation"); Y = lambda I: np.array([[c in q for c in cls] for q in (named(metric, i) for i in I)], np.float32); claim_features.train_image = lambda r: data.load_image(r["id"]); keep = T.OUT
    T.OUT = T.HERE = STORE / "flickr"; T.OUT.mkdir(parents=True, exist_ok=True); T.rows_and_labels = lambda m: ([dict(id=i) for i in fit], Y(fit), [dict(id=i) for i in held], Y(held)); T.train(5, 24, 8, 2e-4); T.apply(SPLITS, 48, 8)
    for s in SPLITS:
        (T.OUT / f"tag_{s}.npz").rename(STORE / f"flickr_{s}.npz")
    T.OUT = keep


def logits(s, arm="flickr"):
    z = np.load(STORE / f"{arm}_{s}.npz"); n = list(map(str, z["names"])); return {str(i): dict(zip(n, map(float, v))) for i, v in zip(z["ids"], z["logits"])}


def belief(metric):
    """Fitted on our drafts of 500 images that neither the captioner nor the eye was trained on."""
    L, cal = logits("B"), set(halves()[1]); q = [(L[r["id"]][o], o in named(metric, r["id"])) for r in cache.load_json(config.CACHE / "pipeline/A_B_lcr4.json") if r["id"] in cal for o in sorted(set(metric.mentions(r["draft"])) - {"orange"})]; x, y = np.array([a for a, _ in q]), np.array([b for _, b in q], float); m, s = x.mean(), x.std(); w, b = C.logistic((x - m) / s, y); print("calibration on", len(q), "claims,", int((1 - y).sum()), "not in the references", flush=True); return float(w / s), float(b - w * m / s)


def system(metric):
    import types
    import eye_system as Y
    w, b = belief(metric); W = Y.Writer(); root = STORE / "as_flickr"; (root / "learned").mkdir(parents=True, exist_ok=True); Y.OUT = STORE / "out_flickr"; Y.OUT.mkdir(exist_ok=True)
    for s in ("cocodev0", "cocodev1", "validation"):
        l = root / f"learned/tag_{s}.npz"; l.unlink(missing_ok=True); l.symlink_to((STORE / f"flickr_{s}.npz").resolve())
    Y.config = types.SimpleNamespace(CACHE=root); cache.save_json([w, b], STORE / "belief_flickr.json"); print("belief", w, b, flush=True)
    for s in STEMS:
        Y.run(s, W, metric, lambda v: float(1 / (1 + np.exp(-(w * v + b)))), False)


def score(metric):
    import eye_law as L
    import eye_system as Y
    R, rows = {}, []
    for s in C.SPLITS:
        z = logits(s)
        for t in ("", "-git") if "dev" in s else ("",):
            for r in cache.load_json(config.CACHE / "pipeline" / f"A_{s}{t}_lcr4.json"):
                m = coco.row(r["id"]); truth = metric.ground_truth(m["objects"], m["captions"]); rows += [(z[r["id"]][o], o not in truth, o) for o in sorted(set(metric.mentions(r["draft"])) - {"orange"})]
    x, y, o = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]); n = {}
    for i in halves()[0]:
        for c in named(metric, i):
            n[c] = n.get(c, 0) + 1
    auc = lambda x, y: round(float(((x[y][:, None] < x[~y][None]).mean() + .5 * (x[y][:, None] == x[~y][None]).mean())), 4); often = np.array([n.get(c, 0) >= 50 for c in o]); hit = np.cumsum(y[np.argsort(x)]); half = int(np.searchsorted(hit, y.sum() / 2)) + 1
    R["COCO claims"] = dict(claims=len(x), wrong=int(y.sum()), auroc=auc(x, y), precision_at_half_recall=round(float(hit[half - 1] / half), 3), objects_in_50_images=dict(claims=int(often.sum()), wrong=int(y[often].sum()), auroc=auc(x[often], y[often])), rarer_objects=dict(claims=int((~often).sum()), wrong=int(y[~often].sum()), auroc=auc(x[~often], y[~often]))); print(R["COCO claims"])
    Y.OUT = STORE / "out_flickr"; S = ("cocodev0", "cocodev1"); raw = {r["id"]: r["draft"] for s in S for r in cache.load_json(Y.P / f"A_{s}_lcr4.json")}; new = {i: t for s in S for i, t in Y.captions(s)["system"].items()}; man = {i: coco.row(i) for i in raw}; m = L.ev()(new, raw, man, metric); u = L.C.utility(m); K = np.random.default_rng(415).integers(0, len(u), (2000, len(u))); R["cocodev"] = dict(U=[round(float(u.mean()), 2), *np.quantile(u[K].mean(1), [.025, .975]).round(2).tolist()], CHAIR_i=round(float(100 * m[:, 2].sum() / m[:, 1].sum()), 2), CIDEr=round(float(m[:, 0].mean()), 4), doubted=sum(len(cache.load_json(Y.OUT / f"sys_{s}.json")["doubted"]) for s in S)); print(R["cocodev"]); T_ = {}
    for s in ("validation", "validation-git"):
        raw = {r["id"]: r["draft"] for r in cache.load_json(Y.P / f"A_{s}_lcr4.json")}; new = Y.captions(s)["system"]; k = L.C.words; R[s] = dict(doubted=len(cache.load_json(Y.OUT / f"sys_{s}.json")["doubted"]), changed=sum(k(new[i]) != k(raw[i]) for i in raw)); T_ |= {f"{s}|{i}": dict(B0=k(raw[i]), rerank=k(raw[i]), LCR=k(new[i])) for i in raw if k(new[i]) != k(raw[i])}; print(s, R[s])
    cache.save_json(R, config.ROOT / "explore/learned/flickr_eye.json"); cache.save_json(T_, L.OUT / "final_texts_flickreye.json"); print(len(T_), "captions for the judge")


if __name__ == "__main__":
    coco.register(); dict(train=train, system=system, score=score)[sys.argv[1]](chair.Chair.load(coco.ROOT / "chair_synonyms.txt"))
