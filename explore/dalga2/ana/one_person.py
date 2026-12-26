"""Is there ONE person in the picture for whom everything that the caption says of its person is true? (protocol, "Doğru şey, yanlış kişi")
    python one_person.py score     Mac GPU, resumes -> one_person_scores.json
    python one_person.py read"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/roots/eylem_sayi", "explore/learned", "explore/zoom", "explore/combined", "")]
import verb_system as VS  # noqa: E402
import verbs as V  # noqa: E402
from lcr import cache, claims, coco, config, data, pipeline  # noqa: E402

coco.register(); PEOPLE = ("man", "woman", "boy", "girl"); COLOURS = ("red", "blue", "green", "yellow", "orange", "pink", "purple", "black", "white", "brown", "gray"); WEAR = set("shirt jacket sweater vest dress suit uniform outfit costume swimsuit shorts pants jeans hat helmet coat top skirt jersey hoodie cap tie robe".split()); OUT, LOW = HERE / "one_person_scores.json", .08; toks = lambda t: re.findall(r"[a-z]+", t.lower())


def questions(t):
    """[(kind, [texts], index of the caption's own)]: what the caption says of its first person, each against its rivals"""
    w = toks(t); at = next((k for k, x in enumerate(w) if x in PEOPLE), None)
    if at is None or "and" in w[at + 1:at + 2]:
        return []
    who, Q = w[at], [("person", [f"a {p}" for p in PEOPLE], PEOPLE.index(w[at]))]; end = next((k for k, x in enumerate(w) if k > at and x in (*PEOPLE, "people", "men", "women", "children", "dog")), len(w))
    for k in range(at + 1, end):
        if w[k] in COLOURS and (g := next((x for x in w[k + 1:k + 4] if x in WEAR), None)):
            Q.append(("colour", [f"a {who} in a {c} {g}" for c in COLOURS], COLOURS.index(w[k])))
    a = next((a for a in VS.W.actions(" ".join(w)) if at < a["at"] < end), None)
    if a and (r := [f for u in sorted(V.rivals(a["lemma"])) if (f := VS.inflect(u, a["word"]))]):
        rest = " ".join(w[a["at"] + 1:]); Q.append(("action", [f"a {who} is {x}" for x in dict.fromkeys([a["word"], *r])], 0))
    return Q


def people(split="validation"):
    """{image: [boxes 0..1 of persons]}"""
    z = np.load(config.CACHE / f"owl/{split}.npz"); q = pipeline.class_queries(); from lcr.vocab import CLASS_INDEX as I; Q = q[[I[p] for p in ("man", "woman", "boy", "girl", "child", "person") if p in I]].astype(np.float32); Q /= np.linalg.norm(Q, axis=1, keepdims=True); out = {}
    for n in range(len(z["count"])):
        c = z["count"][n]; e = z["embeds"][n, :c].astype(np.float32); e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9; s = 1 / (1 + np.exp(-((e @ Q.T + z["shift"][n, :c, None]) * z["scale"][n, :c, None]))); s = s.max(1); keep = []
        for k in np.argsort(-s):
            b = z["boxes"][n, k].astype(float); area = (b[2] - b[0]) * (b[3] - b[1])
            if s[k] < LOW or len(keep) == 6:
                break
            iou = lambda o: (i := max(0, min(b[2], o[2]) - max(b[0], o[0])) * max(0, min(b[3], o[3]) - max(b[1], o[1]))) / (min(area, (o[2] - o[0]) * (o[3] - o[1])) + 1e-9)
            if area > .01 and all(iou(o) < .7 for o in keep):
                keep.append(b.tolist())
        out[f"{split}_{n:04d}"] = keep
    return out


def judged():
    """{(image, caption): attribute or action fault}"""
    S = {}
    for t in ("all_rehearse_flickr_beam_faults", "old_random_rehearse_flickr_beam_faults"):
        L = json.loads((ROOT / f"output/judge/{t}_view/labels.json").read_text())
        for m, k in enumerate(json.loads((ROOT / f"output/judge/{t}/key.json").read_text())["items"]):
            for x, text in k["printed"].items():
                S.setdefault((k["id"], text), [f for f, v in L[str(m + 1)][x].items() if v])
    return S


def score():
    import torch
    from draws import log_prob
    from lcr.captioner import Captioner
    from zoom import encode
    cap = Captioner(decoder_weights=str(config.CACHE / "ckpt/decoder_A.pt")); B, R = people(), cache.load_json(OUT) if OUT.exists() else {}; J = [q for q in judged() if len(B.get(q[0], [])) >= 2 and len(questions(q[1])) >= 2]; print(len(J), "captions about a person among several", flush=True)
    for n, (i, t) in enumerate(J):
        if f"{i}|{t}" in R:
            continue
        im = data.load_image(i).convert("RGB"); W, H = im.size; crops = [im]
        for x0, y0, x1, y1 in B[i]:
            mx, my = .12 * (x1 - x0), .08 * (y1 - y0); crops.append(im.crop((int(max(0, x0 - mx) * W), int(max(0, y0 - my) * H), int(min(1, x1 + mx) * W), int(min(1, y1 + my) * H))))
        Q = questions(t); T = [claims.hyphen(x) for _, X, _ in Q for x in X]; rows = []
        with torch.no_grad():
            for e in encode(cap, crops).float():
                ln = [len(cap.tok(x)["input_ids"]) - 1 for x in T]; lp = np.array(log_prob(cap, e[None], T)) * ln; r, s = [], 0
                for _, X, own in Q:
                    v = lp[s:s + len(X)]; s += len(X); r.append(float(v[own] - np.logaddexp.reduce(v)))
                rows.append(r)
        R[f"{i}|{t}"] = dict(kinds=[k for k, _, _ in Q], whole=rows[0], persons=rows[1:])
        if n % 25 == 0:
            cache.save_json(R, OUT); print(n, "/", len(J), flush=True)
    cache.save_json(R, OUT); print("done", len(R), flush=True)


def read():
    R, J = cache.load_json(OUT), judged(); y = np.array([bool({"attribute", "action"} & set(J[tuple(k.split("|", 1))])) for k in R]); joint = np.array([max(sum(p) for p in r["persons"]) for r in R.values()]); apart = np.array([sum(max(p[c] for p in r["persons"]) for c in range(len(r["kinds"]))) for r in R.values()]); whole = np.array([sum(r["whole"]) for r in R.values()])
    auc = lambda s, y=y: float(np.mean((s[y][:, None] < s[~y][None]) + .5 * (s[y][:, None] == s[~y][None]))); b = np.random.default_rng(415).integers(0, len(y), (2000, len(y))); print(len(y), "captions,", int(y.sum()), "with a wrong attribute or action"); out = {}
    for name, s in dict(one_person=joint, whole_picture=whole, apart=apart, binding=joint - apart, both=joint + whole).items():
        d = [auc(s[k], y[k]) - auc(whole[k], y[k]) for k in b if 0 < y[k].sum() < len(k)]; out[name] = dict(auroc=round(auc(s), 3), above_whole95=np.quantile(d, [.025, .975]).round(3).tolist()); print("  ", name, out[name])
    o = np.argsort(joint)[:14]; K = list(R); [print("     ", round(float(joint[k]), 2), "WRONG" if y[k] else "fine", K[k][11:]) for k in o]; cache.save_json(out, HERE / "one_person.json")


if __name__ == "__main__":
    dict(score=score, read=read)[sys.argv[1]]()
