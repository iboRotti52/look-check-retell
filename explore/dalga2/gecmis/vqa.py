"""Re-test A: does the dropped VQA witness know absent things on Flickr8k? Stored answers, blind AI labels. CPU -> vqa.json"""
import collections, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "explore/flickr/check")]
import thing_reader as X
from lcr import cache, chair, coco, config
coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); inside = lambda w: bool(set(metric.mentions(w)) - {"orange"})
V = cache.load_json(config.CACHE / "pipeline/A_B_look4_vlm.json"); D = {r["id"]: r for r in cache.load_json(config.CACHE / "pipeline/A_B_look4.json")}
PEOPLE = {"man", "woman", "boy", "girl", "person", "child"}
def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool); a, b = s[y], s[~y]; return float(((a[:, None] > b).mean() + .5 * (a[:, None] == b).mean())) if len(a) and len(b) else float("nan")
def boot(s, y, g, n=2000):
    r = np.random.default_rng(415); u, ix = np.unique(g, return_inverse=True); by = [np.where(ix == k)[0] for k in range(len(u))]; o = []
    for _ in range(n):
        k = np.concatenate([by[j] for j in r.integers(0, len(u), len(u))]); o.append(auc(np.asarray(s)[k], np.asarray(y)[k]))
    return np.nanquantile(o, [.025, .975]).round(3).tolist()
T, miss = [], collections.Counter()
for i, c in X.items():
    if c["truth"] == "unclear": continue
    if c["thing"] in PEOPLE: miss["person"] += 1; continue
    v = {x["cls"]: x for x in V.get(i, {}).get("claims", [])}; q = v.get(c["thing"]) or v.get(c["word"])
    if q is None: miss["no stored answer: " + c["thing"]] += 1; continue
    T.append(dict(image=i, thing=c["thing"], word=c["word"], said=c["answer"] == "said", inside=inside(c["word"]), there=c["truth"] == "yes", **{k: q[k] for k in ("vqa_word", "vqa_yes", "vqa_ens", "itm_full", "itm_drop", "itm_crop_att") if q.get(k) is not None}))
R = dict(settled_non_person=len(T), left_out=dict(miss)); print(R)
for name, f in {"all": lambda t: 1, "unsaid": lambda t: not t["said"], "outside the 80": lambda t: not t["inside"], "outside, unsaid": lambda t: not t["inside"] and not t["said"], "inside the 80": lambda t: t["inside"]}.items():
    q = [t for t in T if f(t)]; y = [t["there"] for t in q]; R[name] = dict(n=len(q), absent=len(q) - sum(y))
    for k in ("vqa_word", "vqa_yes", "vqa_ens", "itm_full", "itm_drop", "itm_crop_att"):
        s = [t.get(k, np.nan) for t in q]; R[name][k] = [round(auc(s, y), 3), boot(s, y, [t["image"] for t in q])]
    for th in (.1, .3, .5, .7, .9):
        d = [t for t in q if t["vqa_word"] < th]; R[name][f"doubt < {th}"] = dict(absent=sum(not t["there"] for t in d), there=sum(t["there"] for t in d))
    print(name, json.dumps(R[name]))
for t in sorted(T, key=lambda t: t["vqa_word"])[:40]: print(round(t["vqa_word"], 3), t["thing"], "there" if t["there"] else "ABSENT", t["inside"], "|", D[t["image"]]["draft"])
cache.save_json(R, HERE / "vqa.json")
