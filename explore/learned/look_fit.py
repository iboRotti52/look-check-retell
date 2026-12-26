"""Does Look know whether the eye's name belongs to the thing the caption speaks of? (protocol, "Look'un işi: ad bu şeye mi ait?") CPU, the 92 judged captions of judge tell_fit.
Signal: probability of the told name at one place, by the region eye of namer.py (probe_own). Places: Look's box; the place that looks most like the doubted word (needs no attention); the most typical place of the name; a random other place. Outcome: score of the told caption minus score of the system."""
import json

import numpy as np

import seeing_edits as E
from lcr import cache, coco, config

coco.register(); J = cache.load_json(config.ROOT / "output/judge/tell_fit/labels.json"); Q = cache.load_json(config.ROOT / "output/judge/tell_fit/key.json")["items"]; PR, rows, B = {}, [], E.belief()
for n in range(3):
    q = np.load(config.CACHE / f"learned/probe_own_cocofit{n}.npz"); names = list(map(str, q["names"])); PR |= {str(i): (b.astype(np.float32), s.astype(np.float32)) for i, b, s in zip(q["ids"], q["box"], q["eye"])}
rng = np.random.default_rng(415)
for n, k in enumerate(Q):
    src, i = k["key"].split("|"); st = i[:8] + ("" if src == "beam" else "-" + src); v, box = cache.load_json(E.OUT / f"tell_{st}.json")[i], cache.load_json(E.OUT / f"sys_{st}.json")["doubted"][i]["box"]
    if not box or k["tell"] == k["system"]:
        continue
    b, s = PR[i]; ok = np.isfinite(s).all(1); b, s = b[ok], np.exp(s[ok]); s /= s.sum(1, keepdims=True); c, w = names.index(v["chosen"]), names.index(v["word"]); r = int(np.abs(b - np.array(box, np.float32)).sum(1).argmin()); g = lambda a: J[str(n + 1)][k["letters"][a]]["score"]
    rows.append(dict(id=i, look=s[r, c], word_place=s[s[:, w].argmax(), c], name_best=s[:, c].max(), elsewhere=float(np.mean(s[np.arange(len(s)) != r, c])), d=g("tell") - g("system"), dd=g("tell") - g("draft"), tell=g("tell"), beam=src == "beam"))
d, R = np.array([r["d"] for r in rows]), {}; ids = np.array([r["id"] for r in rows]); u = np.unique(ids); H = [np.concatenate([np.flatnonzero(ids == x) for x in rng.choice(u, len(u))]) for _ in range(2000)]
auc = lambda x, y: np.nan if y.all() or not y.any() else float(((x[y][:, None] > x[~y][None]).mean() + .5 * (x[y][:, None] == x[~y][None]).mean()))
bad = d < 0
for p in ("look", "word_place", "name_best", "elsewhere"):
    x = np.array([r[p] for r in rows]); lo = x < .2; R[p] = dict(auroc_not_worse=round(auc(x, ~bad), 3), ci95=np.nanquantile([auc(x[h], ~bad[h]) for h in H], [.025, .975]).round(3).tolist(), below_02=[int((d[lo] > 0).sum()), int((d[lo] < 0).sum()), int((d[lo] == 0).sum())], above=[int((d[~lo] > 0).sum()), int((d[~lo] < 0).sum()), int((d[~lo] == 0).sum())]); print(p, R[p])
X = {p: np.array([r[p] for r in rows]) for p in ("look", "word_place", "elsewhere")}
for p in ("word_place", "elsewhere"):
    R[f"look - {p}"] = np.nanquantile([auc(X["look"][h], ~bad[h]) - auc(X[p][h], ~bad[h]) for h in H], [.025, .5, .975]).round(3).tolist(); print("look -", p, R[f"look - {p}"])
cache.save_json(dict(n=len(rows), images=len(u), **R), E.HERE / "look_fit.json" if hasattr(E, "HERE") else config.ROOT / "explore/learned/look_fit.json")
