"""Which automatic measures can be believed on Flickr8k? CPU, stored files only; validation.

    LCR_DEVICE=cpu .venv/bin/python explore/flickr/olcum/proxies.py      # -> out/proxies.json   (after sample.py; the fault labels are used if they exist)
Blind judges: output/judge/final_flickr (Claude, `absent`, only changed captions of our model and GIT) and output/judge/flickr_olcum (Astra, `object`, `count`).
"""
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT)]
from lcr import cache, chair, claims, coco, config, data, grounding, guided  # noqa: E402
from lcr.look import iou  # noqa: E402
from lcr.vocab import KIND  # noqa: E402

ids = data.ids("validation"); refs = {i: data.references(i) for i in ids}; metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); T = cache.load_json(HERE / "out/texts.json"); out = {}
tok = lambda s: " ".join(claims.words(" ".join(claims.words(s))))      # twice: "t - shirt" -> "t shirt" -> "tshirt"
vocab = lambda t: {c.cls for c in claims.extract(t)}
things = lambda t: {c.cls for c in claims.extract(t) if c.kind != "person"}
objs = lambda t: set(metric.mentions(t))
said = {i: claims.reference_classes(refs[i]) for i in ids}; said_coco = {i: {m for r in refs[i] for m in objs(r)} for i in ids}; boxes = {i: grounding.class_boxes(i) for i in ids}
NUM = dict(two=2, three=3, four=4, five=5, a=1, an=1, one=1)


# 1. How much does "no reference names it" accuse people? Every human caption against the other four, the draft against the same fours.
def rate(texts, present):
    n = sum(len(vocab(t)) for t in texts); return 100 * sum(len(vocab(t) - p) for t, p in zip(texts, present)) / n
four = [(i, k, claims.reference_classes(refs[i][:k] + refs[i][k + 1:])) for i in ids for k in range(5)]
cap_any = lambda T_, P_: 100 * float(np.mean([bool(vocab(t) - p) for t, p in zip(T_, P_)]))
H, D, P4 = [refs[i][k] for i, k, _ in four], [T[i]["B0"] for i, *_ in four], [p for *_, p in four]
out["unsupported_by_four_references"] = dict(note="share of object words that none of four references names", human_caption=rate(H, P4), our_draft=rate(D, P4), captions_flagged=dict(human=cap_any(H, P4), draft=cap_any(D, P4)), draft_against_all_five=rate([T[i]["B0"] for i in ids], [said[i] for i in ids]))


# 2. Flags against the blind judges, per caption
def number(t):
    """[(class, number)] of 'two brown dogs', 'a dog'"""
    ws = claims.words(t); res = []
    for c in claims.extract(t):
        w = ws[max(0, c.index - 4):c.index]; n = next((NUM[x] for x in reversed(w) if x in NUM), None)
        if n and not (n == 1 and c.word.endswith("s")):
            res.append((c.cls, n))
    return res

SAID = {i: [number(r) for r in refs[i]] for i in ids}
def count_text(i, t):
    """The number differs from every number people wrote for that class, and at least two people wrote one."""
    for c, n in number(t):
        q = [m for r in SAID[i] for k, m in r if k == c]
        if len(q) >= 2 and n not in q:
            return True
    return False
def count_boxes(i, t):
    """The number differs from the number of distinct human boxes of that class (IoU < 0.5 between them); 'a dog' only where no reference writes one."""
    for c, n in number(t):
        if c in boxes[i]:
            keep = []
            for b in boxes[i][c]:
                if not keep or iou(b, np.array(keep)).max() < .5:
                    keep.append(b)
            if (n > 1 and len(keep) != n) or (n == 1 and len(keep) > 1 and not any(k == c and m == 1 for r in SAID[i] for k, m in r)):
                return True
    return False
REC = {r["id"]: {c["cls"]: c for c in r["claims"]} for r in cache.load_json(config.CACHE / "pipeline/A_validation_lcr4.json")}
def renamed(i, t):
    """A thing no reference names, whose place (Look on the draft) is a human box that people call something else."""
    for c in things(t) - said[i]:
        box = REC[i].get(c, {}).get("rec_att", {}).get("box")
        if box is not None and any(iou(np.array(box, np.float32), b).max() >= .5 for k, b in boxes[i].items() if KIND[k] != "stuff"):
            return True
    return False
FLAGS = dict(vocabulary=lambda i, t: bool(vocab(t) - said[i]), vocabulary_things=lambda i, t: bool({c for c in things(t) if KIND[c] == "thing"} - said[i]), coco80=lambda i, t: bool(objs(t) - said_coco[i]), entities_box=lambda i, t: bool(vocab(t) - set(boxes[i])), entities_other_name=renamed)
def agreement(rows, flag):
    f, y = np.array([flag(i, t) for i, t, _ in rows]), np.array([bool(v) for *_, v in rows]); return dict(n=len(y), wrong=int(y.sum()), flagged=int(f.sum()), hit=int((f & y).sum()), precision=round(100 * float((f & y).sum()) / max(int(f.sum()), 1), 1), recall=round(100 * float((f & y).sum()) / max(int(y.sum()), 1), 1))
def labels(tag):
    d = config.ROOT / "output/judge" / tag; return cache.load_json(d / "key.json")["items"], cache.load_json(d / "labels.json") if (d / "labels.json").exists() else None
K, L = labels("final_flickr"); J = {}
for name, src in (("our model", "validation"), ("GIT", "validation-git")):
    for arm in ("B0", "LCR"):
        rows = [(k["id"], k[arm], L[str(n + 1)][k["letters"][arm]]["absent"]) for n, k in enumerate(K) if k["source"] == src]; J[f"{name}, {arm}"] = {f: agreement(rows, g) for f, g in FLAGS.items() if name == "our model" and arm == "B0" or f != "entities_other_name"}
out["flags_vs_claude_absent_changed_captions"] = J
S = cache.load_json(HERE / "out/sample.json"); K2, L2 = labels("flickr_olcum")
if L2:
    rnd = set(S["random"]); one = lambda f, keep: [(k["id"], k["B0"], L2[str(n + 1)][k["letters"]["B0"]][f]) for n, k in enumerate(K2) if keep(k["id"])]; res = {}
    for name, keep in (("random drafts", rnd.__contains__), ("all 200 drafts", lambda i: True)):
        res[name] = dict(object={f: agreement(one("object", keep), g) for f, g in FLAGS.items()}, count=dict(text=agreement(one("count", keep), count_text), human_boxes=agreement(one("count", keep), count_boxes)))
    out["flags_vs_astra"] = res
    out["accused_but_right"] = [dict(id=i, draft=t, words=sorted(vocab(t) - said[i])) for i, t, v in one("object", rnd.__contains__) if not v and vocab(t) - said[i]]
out["count_flags_all_drafts"] = {a: dict(text=sum(count_text(i, T[i][a]) for i in ids), human_boxes=sum(count_boxes(i, T[i][a]) for i in ids)) for a in ("B0", "LCR")}

# 3. What do the human boxes add to the captions?
c_said, c_box = sum(len(said[i]) for i in ids), sum(len(boxes[i]) for i in ids)
out["entities"] = dict(images=sum(bool(boxes[i]) for i in ids), classes_said=c_said, classes_with_box=c_box, boxed_but_not_said=sum(len(set(boxes[i]) - said[i]) for i in ids), said_without_box=sum(len(said[i] - set(boxes[i])) for i in ids))

# 4. Does the sentence score move the way the blind judge does? One caption at a time.
from pycocoevalcap.bleu.bleu import Bleu  # noqa: E402
from pycocoevalcap.cider.cider import Cider  # noqa: E402
from pycocoevalcap.rouge.rouge import Rouge  # noqa: E402
gts = {i: [tok(r) for r in refs[i]] for i in ids}
def per_image(caps):
    g = {i: [tok(caps[i])] for i in ids}; b = Bleu(4).compute_score(gts, g, verbose=0); return dict(CIDEr=np.array(Cider().compute_score(gts, g)[1]), BLEU4=np.array(b[1][3]), ROUGE=np.array(Rouge().compute_score(gts, g)[1])), dict(BLEU1=100 * b[0][0], BLEU4=100 * b[0][3])
at = {i: n for n, i in enumerate(ids)}; git = {r["id"]: r["draft"] for r in cache.load_json(ROOT / "output/reh_exam/data/cache/pipeline/A_validation-git_lcr4.json")}
SC = {}
for src in ("validation", "validation-git"):
    base = git if src.endswith("git") else {i: T[i]["B0"] for i in ids}
    SC[src, "B0"], SC[src, "LCR"] = (per_image(base | {k["id"]: k[a] for k in K if k["source"] == src})[0] for a in ("B0", "LCR"))
res = {}
for m in ("CIDEr", "BLEU4", "ROUGE", "minus_unsupported"):
    d, j = [], []
    for n, k in enumerate(K):
        s = L[str(n + 1)]; j.append(s[k["letters"]["LCR"]]["score"] - s[k["letters"]["B0"]]["score"]); i = k["id"]; d.append(len(vocab(k["B0"]) - said[i]) - len(vocab(k["LCR"]) - said[i]) if m == "minus_unsupported" else float(SC[k["source"], "LCR"][m][at[i]] - SC[k["source"], "B0"][m][at[i]]))
    d, j = np.array(d), np.array(j); src = np.array([k["source"] for k in K])
    for name, w in (("our model", src == "validation"), ("GIT", src == "validation-git"), ("both", src != "")):
        w = w & (j != 0); res.setdefault(name, {})[m] = dict(decided=int(w.sum()), same_direction=int((np.sign(d[w]) == np.sign(j[w])).sum()), opposite=int((np.sign(d[w]) == -np.sign(j[w])).sum()), no_change=int((d[w] == 0).sum()), recall_of_worse=[int(((d < 0) & (j < 0) & w).sum()), int(((j < 0) & w).sum())])
out["metric_direction_vs_judge"] = res

# 5. Caption quality of every stored row; paired image bootstrap of the difference to the draft
CAPS = {a: {i: tok(T[i][a]) for i in ids} for a in T[ids[0]]}; CAPS["B1"] = {r["id"]: tok(guided.b1(r)) for r in cache.load_json(config.CACHE / "pipeline/A_validation_lcr4.json")}
for n, f in (("B0+", "b0plus_s4c_lcr4"), ("CEM+", "ours_cemplus_lcr4"), ("CEM+@masked", "ours_cemplus_lcr4@masked"), ("Ours, no trust term", "ours_s4c_lcr4")):
    p = config.CACHE / f"pipeline/retell_eval_validation_{f}.json"
    if p.exists():
        CAPS[n] = {i: tok(t) for i, t in cache.load_json(p)["captions"].items()}
CAPS["one human caption"] = None; W = np.random.default_rng(415).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 2000) / len(ids); Q = {}; base = per_image(CAPS["B0"])[0]
del CAPS["one human caption"]
for a, c in CAPS.items():
    p, whole = per_image(c); d = p["CIDEr"] - base["CIDEr"]; n = [len(vocab(c[i])) for i in ids]; u = [len(vocab(c[i]) - said[i]) for i in ids]
    Q[a] = dict(whole, ROUGE=100 * float(p["ROUGE"].mean()), CIDEr=float(p["CIDEr"].mean()), CIDEr_minus_draft=[float(d.mean()), *np.quantile(W @ d, [.025, .975]).tolist()], RUOR=100 * sum(u) / sum(n), objects_per_image=sum(n) / len(ids), COCO80_not_said=100 * sum(len(objs(c[i]) - said_coco[i]) for i in ids) / sum(len(objs(c[i])) for i in ids), changed=sum(c[i] != CAPS["B0"][i] for i in ids), changed_ids_judged=sum(c[i] != CAPS["B0"][i] for i in ids if i in {k["id"] for k in K if k["source"] == "validation"}))
out["quality"] = Q
cache.save_json(out, HERE / "out/proxies.json")
import json; print(json.dumps({k: v for k, v in out.items() if k != "accused_but_right"}, indent=1, default=lambda x: round(x, 3)))
