"""What decides an action or a number on the exam? CPU, stored data only.

    python explore/roots/eylem_sayi/signals.py        # -> signals.json
Score = evidence that the word is RIGHT; AUROC of right against wrong (unclear left out), 95% interval over images.
"""
from collections import Counter

import numpy as np

import words as W
from sheets import HERE_JSON
from lcr import cache, coco, config

FAMILY = [("surf", "ride"), ("lay", "sleep", "rest", "nap", "relax"), ("sit", "perch", "rest"), ("hold", "carry"), ("eat", "graze", "feed", "chew", "bite", "lick"), ("look", "watch", "stare", "gaze", "peek", "peer", "face"), ("drive", "travel", "pass", "move", "ride"), ("talk", "speak", "chat"), ("jump", "leap", "fly"), ("cut", "chop", "slice"), ("cook", "prepare", "fry", "grill"), ("skateboard", "ride", "skate"), ("ski", "ride"), ("play", "hit", "swing", "serve"), ("pose", "stand"), ("walk", "cross"), ("kitesurf", "parasail", "windsurf"), ("push", "pull"), ("perch", "stand"), ("pick", "take"), ("land", "fly")]
kin = lambda a: {a}.union(*[f for f in FAMILY if a in f])


def boxes(ids):
    """{image: {class: [area of every instance without crowd]}}, {(image, class) with a crowd box}, of these images only."""
    _, m = None, W.chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); a = cache.load_json(coco.ROOT / "instances_val2014.json"); name = {c["id"]: m.node[c["name"]] for c in a["categories"]}; own = {coco.row(i)["image_id"]: i for i in ids}; out, crowd = {i: {} for i in ids}, set()
    for x in a["annotations"]:
        i = own.get(x["image_id"])
        if i is not None:
            (crowd.add((i, name[x["category_id"]])) if x["iscrowd"] else out[i].setdefault(name[x["category_id"]], []).append(x["bbox"]))
    return out, crowd


def detected(ids):
    """Boxes of the eye head on OWLv2 proposals: {image: {class: [(score, box)]}} after suppression (IoU .5)."""
    out = {}
    for k in range(3):
        z = np.load(config.CACHE / f"learned/probe_own_cocofit{k}.npz"); names = list(z["names"]); where = {i: n for n, i in enumerate(z["ids"])}; todo = [i for i in ids if i in where]
        if not todo:
            continue
        eye, box = z["eye"], z["box"]
        for i in todo:
            s = eye[where[i]].astype(np.float32); s = np.exp(s - s.max(1, keepdims=True)); s /= s.sum(1, keepdims=True); b = box[where[i]].astype(np.float32); q = {}
            for c, n in enumerate(names):
                keep = []
                for j in np.argsort(-s[:, c]):
                    if s[j, c] < .05:
                        break
                    if all(iou(b[j], b[l]) < .5 for l in keep):
                        keep.append(j)
                if keep:
                    q[n] = [(float(s[j, c]), b[j].tolist()) for j in keep]
            out[i] = q
    return out


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1]); x = max(w, 0) * max(h, 0); area = lambda q: (q[2] - q[0]) * (q[3] - q[1]); return x / max(area(a) + area(b) - x, 1e-9)


def says(v):
    """Bucket of a stated number: 1, 2, 3 (three), 4 (exact, more), 'many'."""
    return None if v is None else "many" if v[1] else min(v[0], 4)


def fits(v, n):
    """Does the stated number (least, open) agree with n instances?"""
    return n >= v[0] if v[1] else n == v[0]


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool); return float((s[y][:, None] > s[~y][None]).mean() + .5 * (s[y][:, None] == s[~y][None]).mean()) if y.any() and (~y).any() else np.nan


def show(name, s, y, img, R):
    s, y, img = np.asarray(s, float), np.asarray(y, bool), np.asarray(img); ok = ~np.isnan(s); s, y, img = s[ok], y[ok], img[ok]; u = np.unique(img); at = {i: np.flatnonzero(img == i) for i in u}; r = np.random.default_rng(415); B = []
    for _ in range(1000):
        k = np.concatenate([at[i] for i in r.choice(u, len(u))]); B.append(auroc(s[k], y[k]))
    R[name] = dict(n=int(len(y)), wrong=int((~y).sum()), auroc=round(auroc(s, y), 3), ci95=np.nanquantile(B, [.025, .975]).round(3).tolist()); print(f"{name:55s}", R[name])


def flag(name, f, y, R):
    f, y = np.asarray(f, bool), np.asarray(y, bool); R[name] = dict(flagged_wrong=int((f & ~y).sum()), flagged_right=int((f & y).sum()), wrong=int((~y).sum()), right=int(y.sum())); print(f"{name:55s}", R[name], "precision", round((f & ~y).sum() / max(f.sum(), 1), 2))


if __name__ == "__main__":
    coco.register(); E = [e for e in cache.load_json(HERE_JSON)["items"] if e["label"] != "unclear"]; R = {}; m = W.chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); refs = {e["image"]: coco.row(e["image"])["captions"] for e in E}; own = {i: [] for i in refs}
    for src in ("", "-n1", "-n2"):
        for k in range(3):
            for r in cache.load_json(config.CACHE / f"pipeline/A_cocofit{k}{src}_lcr4.json"):
                if r["id"] in own:
                    own[r["id"]].append((src, W.L.C.words(r["draft"])))
    A = [e for e in E if e["kind"] == "action"]; y = [e["label"] == "right" for e in A]; img = [e["image"] for e in A]; verbs = {i: [Counter(a["lemma"] for a in W.actions(t)) for t in c] for i, c in refs.items()}; lem = [W.lemma(e["word"]) for e in A]
    exact = np.array([sum(a in v for v in verbs[i]) for a, i in zip(lem, img)]); fam = np.array([sum(bool(kin(a) & set(v)) for v in verbs[i]) for a, i in zip(lem, img)]); other = np.array([sum(bool(set(v) - kin(a)) and not kin(a) & set(v) for v in verbs[i]) for a, i in zip(lem, img)]); silent = np.array([sum(not v for v in verbs[i]) for i in img])
    print("== actions"); show("humans: how many of 5 use the verb", exact, y, img, R); show("humans: verb or a kin", fam, y, img, R); show("humans: kin minus another verb", fam - other, y, img, R); flag("no human uses the verb", exact == 0, y, R); flag("no human uses it or a kin", fam == 0, y, R); flag("no kin and >=2 humans use another verb", (fam == 0) & (other >= 2), y, R); flag("no kin and >=3 humans use another verb", (fam == 0) & (other >= 3), y, R); print("right verbs: share of humans who say it", round(float(exact[np.array(y)].mean() / 5), 3), "| wrong:", round(float(exact[~np.array(y)].mean() / 5), 3), "| humans without any action word", round(float(silent.mean() / 5), 3))
    mine = {e["sheet"]: "" if e["source"] == "beam" else "-n1" for e in A}; share = [np.mean([bool(kin(a) & {q["lemma"] for q in W.actions(t)}) for s, t in own[e["image"]] if s != mine[e["sheet"]]]) for a, e in zip(lem, A)]; show("two other own captions (greedy/samples) say it or a kin", share, y, img, R)
    draws = {i: v for k in range(3) for i, v in cache.load_json(config.CACHE / f"learned/draws_cocofit{k}.json").items() if i in refs}; print("exam images with 50 stored captions:", len(draws)); show("50 own captions: share with the verb or a kin", [np.mean([bool(kin(a) & {q["lemma"] for q in W.actions(t)}) for t in draws[i]]) if i in draws else np.nan for a, i in zip(lem, img)], y, img, R)
    print("== numbers"); N = [e for e in E if e["kind"] == "count" and e["cls"]]; y = np.array([e["label"] == "right" for e in N]); img = [e["image"] for e in N]; V = [W.counts(e["caption"], m)[e["cls"]] for e in N]; H, crowd = boxes(refs); D = detected(list(refs)); area = lambda b: b[2] * b[3]
    hum = [[W.counts(t, m).get(e["cls"]) for t in refs[e["image"]]] for e in N]; agree = np.array([np.nan if not any(h) else np.mean([says(q) == says(v) or (v[1] and q[0] >= v[0]) for q in h if q]) for h, v in zip(hum, V)]); show("humans: share that agree on the number", agree, y, img, R); flag("most humans who count say another number", np.nan_to_num(agree, nan=1) < .5, y, R)
    show("two other own captions agree", [np.nan if not (h := [W.counts(t, m).get(e["cls"]) for s, t in own[e["image"]] if s != ("" if e["source"] == "beam" else "-n1") and W.counts(t, m).get(e["cls"])]) else np.mean([says(q) == says(v) for q in h]) for e, v in zip(N, V)], y, img, R)
    big = lambda a, r: sum(x >= r * max(a) for x in a) if a else 0; HA = [[area(b) for b in H[e["image"]].get(e["cls"], [])] for e in N]; kind = np.array([says(v) for v in V], object)
    for r in (0, .1, .2, .3, .5):
        flag(f"human boxes, area >= {r} of the largest, disagree", [bool(a) and not fits(v, big(a, r)) and not (v[1] and (e["image"], e["cls"]) in crowd) for a, v, e in zip(HA, V, N)], y, R)
    for t in (.3, .5):
        DA = [[(q[2] - q[0]) * (q[3] - q[1]) for s, q in D[e["image"]].get(e["cls"], []) if s >= t] for e in N]
        for r in (0, .3, .5):
            flag(f"eye boxes P>={t}, area >= {r}, disagree", [bool(a) and not fits(v, big(a, r)) for a, v in zip(DA, V)], y, R)
    print("by stated number:", {str(k): (int((kind == k).sum()), int((~y[kind == k]).sum())) for k in (1, 2, 3, 4, "many")}); cache.save_json(R, HERE_JSON.parent / "signals.json")
