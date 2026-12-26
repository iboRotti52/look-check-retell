"""The system and its controls on data that was already read (cocodev): beam and git drafts. CPU, after eye_system.py. -> eye_rows.json"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import eye_law as L  # noqa: E402
from lcr import cache, chair, coco  # noqa: E402


def main():
    coco.register(); metric, ev, R = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), L.ev(), {}; ci = lambda v: [round(float(v.mean()), 3), *np.quantile(v[np.random.default_rng(415).integers(0, len(v), (4000, len(v)))].mean(1), [.025, .975]).round(3).tolist()]; pooled = {}
    for src in ("beam", "git"):
        drafts, *_ = L.load("dev", src, metric); D = [cache.load_json(L.OUT / f"eye_{s}{L.TAIL[src]}.json") for s in L.SHARDS["dev"]]; man = {i: coco.row(i) for i in drafts}; C = {a: drafts | {i: v["text"][a] for d in D for i, v in d["doubted"].items()} for a in ("loop", "once", "elsewhere", "cut")} | {"rand": drafts | {i: v["text"]["loop"] for d in D for i, v in d["rand"].items()}}
        U = {}
        for a, c in C.items():
            m = ev(c, drafts, man, metric); U[a] = L.C.utility(m); s = m.sum(0); R[f"{src}|{a}"] = dict(U=ci(U[a]), changed=int(s[6]), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])], CHAIR_i=round(float(100 * s[2] / s[1]), 2), CIDEr=round(float(m[:, 0].mean()), 4)); print(src, a, R[f"{src}|{a}"])
        for a in ("once", "elsewhere", "cut", "rand"):
            pooled.setdefault(a, []).append(U["loop"] - U[a]); R[f"{src}|loop - {a}"] = ci(U["loop"] - U[a])
        first = [v for d in D for v in d["doubted"].values()]; R[f"{src}|look and elsewhere wrote the same"] = f"{sum(v['text']['loop'] == v['text']['elsewhere'] for v in first)} of {len(first)}"; print(src, "same caption from Look's place and elsewhere:", R[f"{src}|look and elsewhere wrote the same"])
    for a, v in pooled.items():
        R[f"mean|loop - {a}"] = ci(np.mean(v, 0)); print("loop -", a, R[f"mean|loop - {a}"])
    cache.save_json(R, HERE / "eye_rows.json")


if __name__ == "__main__":
    main()
