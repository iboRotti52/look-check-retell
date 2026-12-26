"""What is wrong in Flickr8k captions, and what does the system repair? CPU; labels of output/judge/flickr_olcum (Astra, blind).

    .venv/bin/python explore/flickr/olcum/faults.py      # -> out/faults.json
random: the plain rate in the random start of the validation set. whole: all changed captions counted, the unchanged ones from the random images, weighted to the 1,000 images.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT)]
from lcr import cache  # noqa: E402

KINDS = ("object", "action", "count", "attribute", "broken"); FIX = {}
D, S = ROOT / "output/judge/flickr_olcum", cache.load_json(HERE / "out/sample.json"); K, L = cache.load_json(D / "key.json")["items"], cache.load_json(D / "labels.json"); rng = np.random.default_rng(415)
V = lambda k, n, a: (lambda x: [int(any(x[f] for f in KINDS)), int(any(x[f] for f in KINDS if f != "broken")), *(x[f] for f in KINDS)])(L[str(n + 1)][k["letters"][a]])
R = {k["id"]: {a: np.array(V(k, n, a)) for a in ("B0", "LCR")} for n, k in enumerate(K)}; NAMES = ("any", "any_but_language", *KINDS); ch, rnd = set(S["changed"]), S["random"]; rest = [i for i in rnd if i not in ch]; N, C = 1000, len(ch)
band = lambda x, b: [round(float(x), 1), *np.quantile(b, [.025, .975]).round(1).tolist()]
out = dict(images=dict(random=len(rnd), changed=C, judged=len(K)), random={}, whole={}, changed={})
r = np.array([R[i]["B0"] for i in rnd]); B = r[rng.integers(0, len(r), (5000, len(r)))].mean(1); out["random"] = {f: dict(captions=int(r[:, j].sum()), percent=band(100 * r[:, j].mean(), 100 * B[:, j])) for j, f in enumerate(NAMES)}
u = np.array([R[i]["B0"] for i in rest]); c = {a: np.array([R[i][a] for i in sorted(ch)]) for a in ("B0", "LCR")}; w = C / N
iu, ic = rng.integers(0, len(u), (5000, len(u))), rng.integers(0, C, (5000, C))
for j, f in enumerate(NAMES):
    e = {a: (1 - w) * u[:, j].mean() + w * c[a][:, j].mean() for a in c}; b = {a: (1 - w) * u[iu, j].mean(1) + w * c[a][ic, j].mean(1) for a in c}
    out["whole"][f] = dict(draft=band(100 * e["B0"], 100 * b["B0"]), system=band(100 * e["LCR"], 100 * b["LCR"]), difference=band(100 * (e["LCR"] - e["B0"]), 100 * (b["LCR"] - b["B0"])))
    x, y = c["B0"][:, j], c["LCR"][:, j]; out["changed"][f] = dict(draft=int(x.sum()), system=int(y.sum()), repaired=int(((x == 1) & (y == 0)).sum()), broken=int(((x == 0) & (y == 1)).sum()))
T = cache.load_json(HERE / "out/texts.json"); act = {i for i in ch if T[i]["no_action"] == T[i]["B0"]}
for name, q in (("object or word step", sorted(ch - act)), ("action step", sorted(act))):
    x, y = (np.array([R[i][a] for i in q]) for a in ("B0", "LCR")); out["changed"][name] = dict(captions=len(q), **{f: [int(x[:, j].sum()), int(y[:, j].sum())] for j, f in enumerate(NAMES)}, repaired=int(((x[:, 0] == 1) & (y[:, 0] == 0)).sum()), spoiled=int(((x[:, 0] == 0) & (y[:, 0] == 1)).sum()))
# COCO with the same reader and sheet: counts of all_random
q, l = (cache.load_json(ROOT / f"output/judge/all_random/{x}.json") for x in ("key", "labels")); z = np.array([V2 for n, k in enumerate(q["items"]) for V2 in [(lambda x: [int(any(x[f] for f in KINDS)), int(any(x[f] for f in KINDS if f != "broken")), *(x[f] for f in KINDS)])(l[str(n + 1)][k["letters"]["B0"]])]])
bz = z[rng.integers(0, len(z), (5000, len(z)))].mean(1); out["coco_random_draft"] = {f: dict(captions=int(z[:, j].sum()), percent=band(100 * z[:, j].mean(), 100 * bz[:, j]), flickr_minus_coco=band(100 * (r[:, j].mean() - z[:, j].mean()), 100 * (B[:, j] - bz[:, j]))) for j, f in enumerate(NAMES)}
# agreement with the first judge on the same captions: Claude `absent` (final_flickr) and Astra `object`
q, l = (cache.load_json(ROOT / f"output/judge/final_flickr/{x}.json") for x in ("key", "labels")); a = [(l[str(n + 1)][k["letters"][m]]["absent"] > 0, R[k["id"]][m][2] > 0) for n, k in enumerate(q["items"]) if k["source"] == "validation" and k["id"] in R for m in ("B0", "LCR")]; a = np.array(a); po = float((a[:, 0] == a[:, 1]).mean()); pe = float(a[:, 0].mean() * a[:, 1].mean() + (1 - a[:, 0].mean()) * (1 - a[:, 1].mean())); out["claude_absent_vs_astra_object"] = dict(captions=len(a), claude=int(a[:, 0].sum()), astra=int(a[:, 1].sum()), agree=round(100 * po, 1), kappa=round((po - pe) / (1 - pe), 2))
# relative drop, all steps and the object/word step alone; what the 80 COCO objects can reach at all
a = np.array([i in act for i in sorted(ch)]); out["relative_drop_percent"] = {}
for j, f in enumerate(NAMES[:4]):
    for name, keep in (("system", np.ones(C, bool)), ("object and word step only", ~a)):
        y = np.where(keep, c["LCR"][:, j], c["B0"][:, j]); e0, e1 = ((1 - w) * u[:, j].mean() + w * v.mean() for v in (c["B0"][:, j], y)); b0, b1 = ((1 - w) * u[iu, j].mean(1) + w * v[ic].mean(1) for v in (c["B0"][:, j], y)); out.setdefault("level_after_percent", {})[f"{f}, {name}"] = band(100 * e1, 100 * b1); out["relative_drop_percent"][f"{f}, {name}"] = band(100 * (1 - e1 / e0), 100 * (1 - b1 / b0))
from lcr import chair, claims, coco  # noqa: E402
M = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); wrong = [i for i in rnd if R[i]["B0"][2]]; out["reach"] = dict(random_drafts_with_object_fault=len(wrong), of_them_with_a_non_person_coco_object=sum(bool(set(M.mentions(T[i]["B0"])) - {"person"}) for i in wrong), changed_by_the_system=sum(i in ch for i in wrong), objects_per_draft=round(sum(len(claims.extract(T[i]["B0"])) for i in T) / len(T), 3))
cache.save_json(out, HERE / "out/faults.json"); cache.save_json([dict(id=k["id"], random=k["id"] in set(rnd), changed=k["id"] in ch, B0=k["B0"], LCR=k["LCR"], faults={m: [f for f in KINDS if L[str(n + 1)][k["letters"][m]][f]] for m in ("B0", "LCR")}) for n, k in enumerate(K)], HERE / "out/fault_list.json")
for s, v in out.items():
    print("==", s); [print("  ", f, x) for f, x in v.items()]
