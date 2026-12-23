"""Artifact-scoped guards for the S4 witness migration and the blinded pilot.

A report committed to git is not proof that a newly downloaded cache is fixed.
Only a successful local verification with a matching record fingerprint is accepted.
"""
import hashlib
import math
from collections import Counter


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_s4(report, record_sha, bundle_id):
    return bool(
        report.get("mode") == "check4"
        and report.get("records_sha256") == record_sha
        and report.get("bundle_id") == bundle_id
        and report.get("all_region_scores_independently_checked") is True
        and report.get("all_stored_verdicts_preserved") is True
        and report.get("witness_contract_checked", 0)
    )


# Only floating score/weight differences can be numerical noise.
# Match script 39's absolute score tolerance; no relative tolerance.
NUMERIC_ATOL = 3e-5
DECISION = ("verdict", "action", "substitute", "reason", "alt",
            "s_claim", "region_indices", "region_weights", "alt_any", "abstain_class", "tau_claim")
DISPLAY = ("region", "box", "excess", "s_alt")


def numeric_close(x, y):
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(numeric_close(a, b) for a, b in zip(x, y))
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and isinstance(y, (int, float)) and not isinstance(y, bool)
            and math.isfinite(x) and math.isfinite(y)
            and abs(x - y) <= NUMERIC_ATOL)


def claim_identity(claim):
    return tuple(claim.get(k) for k in ("cls", "kind", "word", "index"))


def compare_records(stored, new):
    """Collect all decision drift without modifying either input.

    Counts are field differences, not number of claims. Any non-numerical
    drift, identity change or out-of-tolerance number is a hard blocker.
    """
    changed, rounding, blockers = Counter(), Counter(), Counter()
    examples, blocked = [], []
    for old_row, new_row in zip(stored, new, strict=True):
        if (old_row["id"], old_row["draft"]) != (new_row["id"], new_row["draft"]):
            raise ValueError(f"row mismatch: {old_row['id']} vs {new_row['id']}")
        for idx, (a, b) in enumerate(zip(old_row["claims"], new_row["claims"], strict=True)):
            if claim_identity(a) != claim_identity(b):
                raise ValueError(f"claim identity mismatch: {old_row['id']} at {idx}")
            x, y = a["rec_att"], b["rec_att"]
            for field in DECISION:
                if x.get(field) == y.get(field):
                    continue
                if field in ("s_claim", "region_weights") and numeric_close(x.get(field), y.get(field)):
                    rounding[field] += 1
                    continue
                blockers[field] += 1
                if len(blocked) < 100:
                    blocked.append(dict(id=old_row["id"], cls=a["cls"], claim_index=idx,
                                        field=field, before=x.get(field), after=y.get(field)))
            diff = [field for field in DISPLAY if x.get(field) != y.get(field)]
            for field in diff:
                changed[f"{x.get('action')}:{field}"] += 1
            if diff and len(examples) < 40:
                examples.append(dict(id=old_row["id"], cls=a["cls"], action=x.get("action"),
                                     fields=diff, region=[x["region"], y["region"]],
                                     s_alt=[x.get("s_alt"), y.get("s_alt")]))
    return dict(decisions_identical=not blockers, changed_display_fields=dict(changed),
                numeric_rounding_fields=dict(rounding), blocking_fields=dict(blockers),
                blocking_examples=blocked, examples=examples, absolute_tolerance=NUMERIC_ATOL)


def refresh_pilot_witnesses(key, scored_rows, verified_rows):
    """Rebind only evidence boxes to verified S4; never resample or change labels.

    Verify every sampled claim against the new artifact, even if the claim
    has not been labelled yet. Fail on action, substitute or caption drift.
    """
    rows = {r["id"]: r for r in verified_rows}
    items = {it["item"]: it for it in key["items"]}
    lookup = {}
    for focus in key["focus"]:
        row = rows[focus["id"]]
        item = items[focus["item"]]
        if item["image"] != row["id"] or item["caption"] != row["draft"]:
            raise ValueError(f"pilot caption drift: {focus['id']}")
        claim = row["claims"][focus["claim_index"]]
        rec = claim["rec_att"]
        if (claim["cls"], claim["word"], claim["kind"]) != (focus["cls"], focus["word"], focus["kind"]):
            raise ValueError(f"pilot claim drift: {focus['id']} {focus['claim_index']}")
        if (rec.get("action"), rec.get("substitute") or "") != (focus["s4_action"], focus.get("substitute") or ""):
            raise ValueError(f"pilot decision drift: {focus['id']} {focus['cls']}")
        lookup[(focus["id"], focus["claim_index"])] = (focus, rec)
    refreshed = []
    for scored in scored_rows:
        focus, rec = lookup[(scored["id"], scored["claim_index"])]
        if (scored["cls"], scored["stratum"], scored["s4_action"], scored.get("substitute") or "") != (
                focus["cls"], focus["stratum"], focus["s4_action"], focus.get("substitute") or ""):
            raise ValueError(f"scored pilot identity drift: {scored['id']}")
        refreshed.append(dict(scored, look_region=rec["region"], look_box=rec["box"]))
    return refreshed
