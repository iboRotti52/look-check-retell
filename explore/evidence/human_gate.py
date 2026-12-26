"""S-human: LCR-S's 'is this claim wrong?' gate, fitted on human object labels (PLAN.md). Drop-in for lcr.subtract.flagged.

    models = dict(human=json.load(open("explore/evidence/human_gate.json")))
    human_gate.flagged(row, sig, share, models, "S-human")          # same arguments and result as subtract.flagged

A second witness, if a gate uses it, is read from sig[class]["vqa_word"] (`with_witness` puts it there).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lcr import claims, subtract, trust  # noqa: E402

FEATURES = ("margin", "share", "lp", "vis_gain", "entropy", "region_margin", "look_excess", "look_weight", "look_area", "vqa_word")
UNLABELLED = ("same", "s4", "skip")


def values(claim: dict, sig: dict, share: dict) -> dict | None:
    """Every signal of one claim; None where LCR-S may not touch it (persons, stuff, skipped, no threshold)."""
    if not subtract.eligible(claim, sig):
        return None
    r, s = claim["rec_att"], sig[claim["cls"]]
    top = (r.get("regions") or [{}])[0]
    b = top.get("box") or [0., 0., 0., 0.]
    return dict(margin=r["s_image_veto"] - r["tau_claim"], share=share.get(claim["cls"], 0.), lp=s["lp"], vis_gain=s["vis_gain"],
                entropy=s["entropy"], region_margin=r.get("s_claim", np.nan) - r["tau_claim"], look_excess=top.get("excess", np.nan),
                look_weight=top.get("attention_weight", np.nan), look_area=max(b[2] - b[0], 0) * max(b[3] - b[1], 0),
                vqa_word=s.get("vqa_word", np.nan))


def with_witness(sig: dict, witness: dict) -> dict:
    """One image's signals with P(yes) of the VQA model added per class. Inputs are not modified."""
    return {c: dict(s, **({"vqa_word": witness[c]} if c in witness else {})) for c, s in sig.items()}


def coco_object(draft: str, claim: dict, metric) -> str | None:
    """The COCO class CHAIR counts for this claim's word in this draft ('tennis racket', 'purse'), or None."""
    ws = [metric.singular(w) for w in claims.words(draft)]
    at = next((c.index for c in claims.extract(draft) if c.cls == claim["cls"]), None)
    if at is None or claim["cls"] == "glasses":              # eyewear; CHAIR would read 'wine glasses'
        return None
    for i in (at - 1, at):
        pair = metric.double.get(" ".join(ws[i:i + 2])) if i >= 0 else None
        if pair is not None:
            return metric.node.get(pair)
    return metric.node.get(ws[at])


def p_right(gate: dict, v: dict) -> float:
    x = [v[f] for f in gate["features"]]
    if not np.isfinite(x).all():
        raise ValueError(f"signal missing for this gate: {[f for f in gate['features'] if not np.isfinite(v[f])]}")
    return trust.p_supported(gate, x)


def flagged(row: dict, sig: dict, share: dict, models: dict, gate: str = "S-human") -> list[dict]:
    """Claims the gate distrusts, in caption order; at most `max_flags`, the most distrusted ones."""
    g, labelled, hit = models["human"]["gates"][gate], set(models["human"]["labelled_classes"]), []
    if g["unlabelled"] not in UNLABELLED:
        raise ValueError(g["unlabelled"])
    for j, c in enumerate(row["claims"]):
        v = values(c, sig, share)
        if v is None:
            continue
        if c["cls"] not in labelled and (g["unlabelled"] == "skip" or
                                         g["unlabelled"] == "s4" and c["rec_att"]["action"] not in ("replace", "remove")):
            continue
        p = p_right(g, v)
        if p < g["threshold"]:
            hit.append((p, j))
    return [row["claims"][j] for j in sorted(j for _, j in sorted(hit)[:g["max_flags"]])]
