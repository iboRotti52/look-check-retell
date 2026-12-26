"""Turn pipeline rows into evidence tokens for each compared system."""
from __future__ import annotations

import numpy as np

from . import check, corrupt, pipeline, retell
from .vocab import CLASSES, CLASS_INDEX, KIND

MODES = ("ours", "b3", "b2", "b0plus")
MAX_TAGS = 6


def image_tags(scores: np.ndarray, t_support: float, n: int = MAX_TAGS) -> list[tuple[str, float]]:
    """B2 evidence: the detector's most confident vocabulary classes for the whole image."""
    if len(scores) == 0:
        return []
    best = scores.max(axis=0)
    order = np.argsort(-best)[:n]
    return [(CLASSES[j], float(best[j])) for j in order if best[j] >= t_support]


def tag_feature(cls: str, s: float):
    rec = dict(claim=cls, alt="", s_claim=0.0, s_alt=0.0, s_image=s, box=[], region=-1, excess=0.0, verdict="tag")
    return retell.record_features(rec, None)


def records_for(row: dict, mode: str, th: dict) -> list[dict]:
    """Finalised claim records of one image for 'ours' (attention regions) or 'b3' (detector regions)."""
    key = "rec_att" if mode == "ours" else "rec_det"
    return [pipeline.finalise(c[key], th) for c in row["claims"]]


def features(row: dict, mode: str, th: dict, prop: dict, scores: np.ndarray, *,
             rng: np.random.Generator | None = None, rho: float = 0.0, p_drop: float = 0.0,
             table: dict | None = None, present: set[str] | None = None,
             override: list[dict] | None = None) -> tuple[list[tuple], dict]:
    """Evidence tokens for one image.

    Training-time options: `rho` corrupts a claim's label (same region, scores
    recomputed), `p_drop` drops individual tokens. `override` replaces the
    records (used by the evidence interventions). Returns (features, info).
    """
    info = dict(n=0, corrupted=0, verdicts=[], recs=[], true=[])
    if mode == "b0plus":
        return [], info
    if mode == "b2":
        feats = [tag_feature(c, s) for c, s in image_tags(scores, th["t_support"])]
        if rng is not None and p_drop > 0:
            feats = [f for f in feats if rng.random() >= p_drop]
        info["n"] = len(feats)
        return feats, info
    key = "rec_att" if mode == "ours" else "rec_det"
    recs = []
    for i, c in enumerate(row["claims"]):
        raw, true = c[key], c["cls"]
        if rho > 0 and raw.get("check") in ("v2", "v3", "v4"):
            # relabel() would re-decide a corrupted claim with the round-1 threshold rule while real claims carry
            # verifier verdicts -> Retell could learn 'round-1 style verdict = corrupted'. Corruption must re-score
            # the verifier for the new word first (docs/CHECK_V2.md, open item for Retell).
            raise NotImplementedError("Use unified LCR records to rescore calibrated synthetic corruption")
        if override is None and rng is not None and rho > 0 and KIND[c["cls"]] != "person" and rng.random() < rho:
            cand = [a for a in c["blip_alts"] if a not in (present or set()) and KIND[a] != "person"]
            new = cand[0] if cand else corrupt.corrupt_label(c["cls"], present or set(), table or {}, rng)
            if new is not None:
                raw = pipeline.relabel(raw, new, prop, scores, [c["cls"], *c["blip_alts"]])
                info["corrupted"] += 1
        recs.append(pipeline.finalise(raw, th)); info["true"].append(true)
    if override is not None:
        recs = override
    info["recs"] = recs
    feats = []
    for r in recs:
        # One evidence token per actually inspected region. No averaging away its identity.
        for token in (r.get("regions") or [r]):
            if r.get("check") == "lcr":
                # A different region lacking the claim must not contradict a claim
                # that another attended region supports. Preserve local scores and
                # use the combined claim verdict as the caption-level instruction.
                token = dict(token, local_verdict=token["verdict"], verdict=r["verdict"],
                             action=r.get("action", ""), substitute=r.get("substitute", ""))
                ts = token["thresholds"]["support"]
                # raw-logit records gate the alternative on its own class threshold inside RegionChecker
                if token.get("score_scale") != "raw_logit" and (ts is None or token["s_alt"] < ts):
                    token["alt"] = ""   # a candidate below presence threshold is no replacement evidence
            if rng is not None and p_drop > 0 and rng.random() < p_drop:
                continue
            emb = prop["embeds"][token["region"]].astype(np.float32) if token["region"] >= 0 else None
            feats.append(retell.record_features(token, emb))
            info["verdicts"].append(token["verdict"])
    info["n"] = len(feats)
    return feats, info


TRUST_SCALE = 2.0      # logits; about the median distance of a kept B claim from its threshold


def withdraw(rec: dict) -> dict:
    """The record Check would have written had the detector missed this kept claim by the margin it now clears:
    scores mirrored around the class threshold, so scores, verdict and action still agree with each other."""
    tau = rec["tau_claim"]
    flip = lambda s: tau - abs(s - tau)
    out = dict(rec, s_claim=flip(rec["s_claim"]), verdict="contradicted", action="remove", substitute="")
    out["regions"] = [dict(t, s_claim=flip(t["s_claim"]), verdict="uncertain") for t in rec.get("regions", [])]
    return out


def counterfactual(recs: list[dict], true: list[str], target: set[str], present: set[str],
                   rng: np.random.Generator, kinds=("withdraw", "mislead"), trust: bool = True):
    """Change the evidence for ONE class that the target caption names (docs/RETELL_S4_PROTOKOL.md, CEM).

    withdraw: a kept claim's record becomes a consistent `remove`. mislead: a corrupted claim whose correct
    substitute Check found gets a class no reference mentions instead. Returns (records, class, kappa) or None;
    kappa in [0, 1] is how far the detector was from its threshold, i.e. how much this evidence deserves trust.
    """
    options = []
    for i, (r, t) in enumerate(zip(recs, true)):
        if r.get("tau_claim") is None or KIND[r["claim"]] == "person":
            continue
        if "withdraw" in kinds and r["action"] == "keep" and r["claim"] == t and t in target:
            options.append((i, "withdraw", t))
        if "mislead" in kinds and r["action"] == "replace" and r["claim"] != t and r["substitute"] == t and t in target:
            options.append((i, "mislead", t))
    if not options:
        return None
    i, kind, cls = options[int(rng.integers(len(options)))]
    r = recs[i]
    if kind == "withdraw":
        new = withdraw(r)
    else:
        absent = [c for c in CLASSES if c not in present and KIND[c] == KIND[cls] and c != r["claim"]]
        wrong = str(rng.choice(absent))
        new = dict(r, alt=wrong, substitute=wrong,
                   regions=[dict(t, alt=wrong if t["alt"] == cls else t["alt"]) for t in r.get("regions", [])])
    kappa = min(1.0, abs(r["s_claim"] - r["tau_claim"]) / TRUST_SCALE) if trust else 1.0
    return [*recs[:i], new, *recs[i + 1:]], cls, kappa


def withdrawn_target(reference: str, recs: list[dict], cls: str) -> str | None:
    """CEM+: the sentence that agrees with a withdrawn record, i.e. the reference without that phrase (shortest safe cut of
    LCR-S). None for a misleading substitute or if no whole phrase can leave the sentence."""
    from . import subtract
    if not any(r["claim"] == cls and r.get("action") == "remove" for r in recs):
        return None
    cuts = subtract.candidates(reference, cls)
    return min(cuts, key=cuts.get) + " ." if cuts else None


def false_evidence(recs: list[dict], absent: list[str], rng: np.random.Generator) -> list[dict]:
    """H4 false-evidence condition: the alternative LABEL of each contradicted record is
    swapped for a class that is absent from the image; scores, region and verdict are kept.
    Check's chosen substitute (a replace) becomes that same false label, so the true
    substitute cannot leak into the false-evidence run through the action fields."""
    out = []
    for r in recs:
        r = dict(r)
        if r["verdict"] == "contradicted" and absent:
            r["alt"] = str(rng.choice(absent))
            if r.get("substitute"):
                r["substitute"] = r["alt"]
            # The pathway reads the region tokens. Their local verdict is never "contradicted" in S4 records, so they
            # must follow the claim's verdict (explore/redteam/REVIEW.md, F1); before this fix they kept the true label.
            if "regions" in r:
                r["regions"] = [dict(t, alt=r["alt"]) for t in r["regions"]]
        out.append(r)
    return out


def endorse(rec: dict) -> dict:
    """Mirror image of `withdraw`: the record Check would have written had it found the claimed object."""
    tau = rec["tau_claim"]
    flip = lambda s: tau + abs(s - tau)
    out = dict(rec, s_claim=flip(rec["s_claim"]), verdict="supported", action="keep", substitute="")
    out["regions"] = [dict(t, s_claim=flip(t["s_claim"]), verdict="supported") for t in rec.get("regions", [])]
    return out


def reverse_evidence(recs: list[dict]) -> list[dict]:
    """Every decision turned round: keep -> remove, contradicted -> keep. Persons and skipped claims are unchanged. A
    system that reads the content must drop kept words and keep doubted ones; masking changes the same images."""
    out = []
    for r in recs:
        fixed = r.get("tau_claim") is None or KIND[r["claim"]] == "person"
        act = r.get("action")
        out.append(r if fixed else withdraw(r) if act == "keep" else endorse(r) if act in ("replace", "remove") else r)
    return out


__all__ = ["features", "counterfactual", "withdraw", "records_for", "false_evidence", "endorse", "reverse_evidence", "image_tags", "MODES", "CLASS_INDEX", "check"]
