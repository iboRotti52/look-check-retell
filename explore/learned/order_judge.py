"""Texts for the blind comparison of the two selection rules (protocol, "Look önce mi"). -> out/order_texts.json; then judge_distinct.py make order_fit explore/combined/out/order_texts.json draft system order"""
import numpy as np

import eye_law as L
from lcr import cache

T, N = {}, {}
for s, src in [(f"cocofit{k}", "beam") for k in range(3)] + [("cocofit0-n1", "n1"), ("cocofit0-n2", "n2")]:
    D = cache.load_json(L.OUT / f"sys_{s}.json"); raw = {r["id"]: L.C.words(r["draft"]) for r in cache.load_json(L.P / f"A_{s}_lcr4.json")}; (T if src == "beam" else N).update({f"{src}|{i}": dict(draft=raw[i], system=v["text"]["system"], order=v["text"]["order"]) for i, v in D["doubted"].items() if v["text"]["system"] != v["text"]["order"]})
k = sorted(N); k = [k[i] for i in sorted(np.random.default_rng(415).permutation(len(k))[:60])]; print(len(T), "beam,", len(N), "from n1 and n2, judged", len(k)); cache.save_json(T | {i: N[i] for i in k}, L.OUT / "order_texts.json")
