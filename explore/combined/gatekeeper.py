"""Which gate decides, and P(right) of claims under it. One place for every script of the final run.

    python explore/combined/gatekeeper.py export      # once: gate_stack.json and the learned scores of cocofit and cocodev from the training run
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[1])]
from lcr import cache, config, trust  # noqa: E402

P, PRIMARY = config.CACHE / "pipeline", "stack"


def gate(name=PRIMARY):
    """stack: detector margin, share of draws, learned Check. clean: without the learned Check. vqa: clean with the VQA witness."""
    return cache.load_json(HERE / dict(stack="gate_stack.json", clean="gate_clean.json", vqa="gate.json")[name])


def add_learned(T, stem):
    """Put the learned logit on every claim of A_<stem>_lcr4; nan where the claim has none or the file does not exist."""
    f = P / f"A_{stem}_lcr4_learned.json"; S = cache.load_json(f) if f.exists() else {}
    for t in T:
        t["learned"] = S.get(t["id"], {}).get(t["cls"], np.nan)
    return T


def p_right(g, T):
    """P(right) of every claim. A claim without a learned score is judged by the clean gate; a whole file without scores is an error."""
    if not T:
        return np.zeros(0)
    X = lambda q, rows: np.array([[t[f] for f in q["features"]] for t in rows], float); p = lambda q, x: 1 / (1 + np.exp(-(q["w"][0] + (x - np.asarray(q["mu"])) / np.asarray(q["sd"]) @ np.asarray(q["w"][1:]))))
    if "learned" not in g["features"]:
        return p(g, X(g, T))
    lost = np.array([np.isnan(t.get("learned", np.nan)) for t in T])
    if lost.mean() > .02:
        raise SystemExit(f"{int(lost.sum())} of {len(T)} claims have no learned score: run explore/learned/apply.py")
    out = np.zeros(len(T)); out[~lost] = p(g, X(g, [t for t, l in zip(T, lost) if not l]))
    if lost.any():
        c = gate("clean"); out[lost] = p(c, X(c, [t for t, l in zip(T, lost) if l]))
    return out


def export():
    g = cache.load_json(HERE.parent / "learned" / "stack.json")["gate"]; cache.save_json(dict(g, features=["margin", "share", "learned"], samples=50, name="stack", fitted_on="cocofit beam drafts, human object labels; learned Check trained on COCO train2014"), HERE / "gate_stack.json")
    Z = np.load(config.CACHE / "learned" / "scores.npz")
    for s in ("cocofit0", "cocofit1", "cocofit2", "cocodev0", "cocodev1"):
        out = {}
        for (i, src, c, _), v in zip(Z[f"{s}|key"], Z[f"{s}|all"]):
            out.setdefault(src, {}).setdefault(i, {})[c] = float(v)
        for src, q in out.items():
            cache.save_json(q, P / f"A_{s}{'' if src == 'beam' else '-' + src}_lcr4_learned.json"); print(s, src, len(q))


if __name__ == "__main__":
    dict(export=export)[sys.argv[1]]()
