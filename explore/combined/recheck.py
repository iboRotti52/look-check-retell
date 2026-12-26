"""The frozen system (filter included) with and without the VQA witness on data already read (BLIP and GIT drafts of COCO dev). Descriptive. CPU."""
import json, runpy, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE.parents[1] / "scripts")]
import final as Fi, final_gate as G  # noqa: E402
from compare import utility  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402
coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = runpy.run_path(str(config.ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair")
T0 = G.load(); src = np.array([t["src"] for t in T0]); y = np.array([t["right"] for t in T0]); gates = {"+vqa": cache.load_json(HERE / "gate.json")}
for n in ("belief", "+lp"):
    f = G.MODELS[n]; gates[n] = dict(G.fit(np.c_[tuple(np.array([t[k] for t in T0]) for k in f)].astype(float), y, src, [0]), features=f)
zoom = {(i, c): v["text"] for s in ("cocodev0", "cocodev1") for i, q in cache.load_json(HERE.parent / "zoom" / "out" / f"zoom_{s}.json").items() for c, v in q.items()}
for name, splits in (("BLIP dev", ["cocodev0", "cocodev1"]), ("GIT", ["cocodev0-git", "cocodev1-git"])):
    rows, T, texts = Fi.load(splits, metric)
    if name == "BLIP dev":
        for k in texts: texts[k]["cut"] = zoom.get(k, {}).get("cut")
    for g, gate in gates.items():
        drafts, S, todo, p = Fi.systems(rows, T, texts, gate); M = {i: coco.row(i) for i in drafts}
        m, d = (ev["score_captions"](c, drafts, M, metric) for c in (S["LCR"], drafts)); N = len(drafts); w = np.random.default_rng(415).multinomial(N, np.full(N, 1 / N), 2000) / N
        u = utility(m); ch = lambda a, q: 100 * (q @ a[:, 2]) / (q @ a[:, 1]); one = np.ones(N); s = m.sum(0); q = np.quantile(ch(m, w) - ch(d, w), [.025, .975])
        print(f"{name:8s} gate {g:7s} doubts {len(todo)} U {u.mean():+.2f} {np.quantile(w @ u, [.025, .975]).round(2)} removed {int(s[7])}/{int(s[8])} added {int(s[9])}/{int(s[10])} CHAIR_i {ch(d, one):.2f}->{ch(m, one):.2f} diff {ch(m, one) - ch(d, one):+.2f} {q.round(2)}")
