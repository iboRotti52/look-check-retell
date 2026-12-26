"""When should Retell act on Check? P(claim supported) from the detector's margin and the captioner's own confidence.

Fitted once on B_fit with the automatic reference proxy (docs/RETELL_S4_PROTOKOL.md, LCR-A). Check is not changed:
this only decides whether its contradiction is worth acting on. With a repair and a loss valued equally, acting
pays exactly when P(supported) < 0.5, so there is no threshold to tune.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

FEATURES = ("detector_margin", "lp", "vis_gain", "entropy")


def features(claim: dict, sig: dict) -> list[float] | None:
    """None where the rule does not apply: persons, skipped claims, classes without a threshold."""
    r = claim["rec_att"]
    if claim["kind"] == "person" or r.get("action") == "skip" or r.get("tau_claim") is None or claim["cls"] not in sig:
        return None
    s = sig[claim["cls"]]
    return [r["s_image_veto"] - r["tau_claim"], s["lp"], s["vis_gain"], s["entropy"]]


def fit(x: np.ndarray, supported: np.ndarray, ridge: float = 1e-4) -> dict:
    mu, sd = x.mean(0), x.std(0)
    z, t = np.c_[np.ones(len(x)), (x - mu) / sd], np.where(supported, 1.0, -1.0)
    w = minimize(lambda w: np.logaddexp(0, -t * (z @ w)).mean() + ridge * (w[1:] ** 2).sum(), np.zeros(z.shape[1])).x
    return dict(features=list(FEATURES), mu=mu.tolist(), sd=sd.tolist(), w=w.tolist(), n=len(x))


def p_supported(model: dict, x) -> float:
    z = (np.asarray(x, float) - model["mu"]) / np.asarray(model["sd"])
    return float(1 / (1 + np.exp(-(model["w"][0] + z @ np.asarray(model["w"][1:])))))


def arbitrate(row: dict, sig: dict, model: dict, proactive: bool = False) -> dict:
    """The row with each S4 instruction kept only where acting has positive expected value (LCR-A); `proactive`
    also acts on distrusted claims S4 kept, by banning the word (LCR-A+). The input row is not modified."""
    out = []
    for c in row["claims"]:
        r, x = c["rec_att"], features(c, sig)
        p = None if x is None else p_supported(model, x)
        if r.get("action") in ("replace", "remove") and (p is None or p >= 0.5):
            r = dict(r, action="keep_elsewhere", substitute="")
        elif proactive and p is not None and p < 0.5 and r.get("action") in ("keep", "keep_elsewhere"):
            r = dict(r, action="remove", substitute="")
        out.append(dict(c, rec_att=r, p_supported=p))
    return dict(row, claims=out)
