"""What the choice rule "say" does to the main numbers on cocodev (2,000 pictures per captioner). CPU, reads stored candidates; the last step (once.py) is applied to every row."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import say as S  # noqa: E402
from once import once  # noqa: E402
from lcr import cache, chair, coco  # noqa: E402

coco.register(); m = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); draw = np.random.default_rng(415)
for name, stems in dict(ours=("cocodev0", "cocodev1"), GIT=("cocodev0-git", "cocodev1-git")).items():
    R, raw = {}, {}
    for s in stems:
        raw |= {r["id"]: r["draft"] for r in cache.load_json(S.Y.P / f"A_{s}_lcr4.json")}
        for a, c in S.rows(s).items():
            R.setdefault(a, {}).update({i: once(t) for i, t in c.items()})
    ids = sorted(raw); T = {i: m.ground_truth(coco.row(i)["objects"], coco.row(i)["captions"]) for i in ids}; said = lambda t: set(m.mentions(t)) - {"orange"}; D = {i: said(raw[i]) for i in ids}; b = draw.integers(0, len(ids), (2000, len(ids))); U = {}
    for a in ("words", "system", "say", "say_no_look", "say_elsewhere", "say_no_eye"):
        u, w, n = [], 0, 0
        for i in ids:
            o = said(R[a][i]); gone, new = D[i] - o, o - D[i]; u.append(len(gone - T[i]) - len(gone & T[i]) - len(new - T[i]) + len(new & T[i])); w += len(o - T[i]); n += len(o)
        U[a] = 100 * np.array(u, float); ci = lambda d: np.percentile(d[b].mean(1), [2.5, 97.5]).round(2); print(f"{name:5s}{a:14s} U {U[a].mean():.2f} {ci(U[a])}  CHAIR_i {100 * w / n:.2f}  minus words {(U[a] - U['words']).mean():.2f} {ci(U[a] - U['words'])}", f" minus system {(U[a] - U['system']).mean():+.2f} {ci(U[a] - U['system'])}" if "system" in U else "")
