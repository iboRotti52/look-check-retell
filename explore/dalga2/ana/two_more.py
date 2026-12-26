"""The stated number once more (two.py), with the pictures that were missing this morning: Flickr8k validation (ours, GIT) and the free COCO drafts. No edit here was ever shown to a judge.   python two_more.py [sheets]"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import two as T2  # noqa: E402
from lcr import cache, config  # noqa: E402

M, ROOT = T2.M, T2.ROOT; M.setup([M.Eyes(f"cocofit{k}") for k in range(3)]); z = np.load(ROOT / "output/reh_exam2/data/cache/learned/rival/tag_validation.npz")
M.EY["validation"] = type("E", (), dict(w={str(i): 1 / (1 + np.exp(-x.astype(float))) for i, x in zip(z["ids"], z["logits"])}, at={str(n): k for k, n in enumerate(z["names"])}))
shown = {k["id"] for t in ("sorulmayan_number",) for k in cache.load_json(ROOT / f"output/judge/{t}/key.json")["items"]}
for f in ("number_judge_key", "number_judge_up_key"):
    shown |= {t["image"] for t in cache.load_json(ROOT / f"explore/roots/eylem_sayi/{f}.json")}
X = {k: v for k, v in cache.load_json(HERE / "two_texts.json").items()}; have = {k.split("|")[1] for k in X}; print("from this morning, unjudged:", len(X))
for s in ("validation", "validation-git", "cocodev0-n1", "cocodev1-n1", "cocodev0-n2", "cocodev1-n2", "cocofit0-n1", "cocofit0-n2"):
    P = ROOT / ("output/reh_exam2/" if s[0] == "v" else "") / "data/cache/pipeline"; n = 0; C = cache.load_json(P / f"A_{s}_lcr4.json")
    for r in C:
        i, t = r["id"], M.norm(r["draft"])
        if i not in shown and i not in have and (e := T2.two(i, t)):
            X[f"{s}|{i}"] = dict(LCR=t, number=e); have.add(i); n += 1
    print(s, len(C), "captions,", n, "new edits")
X = {k: v for k, v in X.items() if "two" in v["LCR"].split() and "two" not in v["number"].split()}; print(len(X), "in all with the word two itself"); [print("  ", v["LCR"], "=>", v["number"]) for k, v in X.items() if k.startswith("val")]
if len(sys.argv) > 1:
    import judge_distinct as J
    import named
    p = HERE / "two_more_texts.json"; cache.save_json(X, p); get = named.fetch; named.fetch = lambda ids: get([i for i in ids if i.startswith("coco")]); J.make("final_two", str(p), "LCR", "number")
