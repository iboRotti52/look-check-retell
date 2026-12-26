"""The rule without labels: error rate and gain estimated from the gate's own probabilities (protocol, "Etiketsiz kural").

    python explore/combined/labelfree.py estimate          # CPU -> labelfree.json
"""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import compare as C  # noqa: E402
import law  # noqa: E402
from law import expected_gain  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402


def adapt(p, prior, steps=2000, tol=1e-10):
    """EM under prior shift (Saerens et al. 2002). p: P(right) from a gate fitted where the wrong rate was `prior`. -> (adapted P(right), wrong rate)"""
    w, pi = 1 - np.asarray(p, float), prior
    for _ in range(steps):
        a, b = w * pi / prior, (1 - w) * (1 - pi) / (1 - prior); q = a / (a + b); new = float(q.mean())
        if abs(new - pi) < tol:
            break
        pi = new
    return 1 - q, new


def estimate():
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); K, gate, D = cache.load_json(HERE / "law_parameters.json"), cache.load_json(HERE / "gate_clean.json"), cache.load_json(HERE / "law_dev.json"); R, near, inside = {}, 0, 0
    for s in law.SOURCES:
        T, p, rows = law.doubts(s, metric, gate); q, pi = adapt(p, K["beam"]["pi"]); y = np.array([t["right"] for t in T]); fixed, moved = C.worst(T, p), C.worst(T, q); u = expected_gain(q, fixed, K["a"], K["b"], len(rows)); lo, hi = D[s]["ci95"]
        R[s] = dict(pi=float((~y).mean()), pi_hat=pi, U=D[s]["U"], ci95=[lo, hi], expected_U=u, expected_U_no_shift=expected_gain(p, fixed, K["a"], K["b"], len(rows)), inside=lo <= u <= hi, doubted=len(fixed), doubted_adapted=len(moved), adapted_wrong=int(sum(not y[j] for j in moved.values())))
        near += abs(pi - R[s]["pi"]) <= .03; inside += R[s]["inside"]; print(s, {k: round(v, 3) if isinstance(v, float) else v for k, v in R[s].items()})
    order = [sorted(law.SOURCES, key=lambda s: R[s][k]) for k in ("pi", "pi_hat")]; R["A"] = dict(near=near, same_order=order[0] == order[1], inside=inside, holds=near == 4 and order[0] == order[1] and inside >= 3); print(R["A"]); cache.save_json(R, HERE / "labelfree.json")


if __name__ == "__main__":
    coco.register(); dict(estimate=estimate)[sys.argv[1]]()
