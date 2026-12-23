"""Pure validation of frozen S4 development record membership."""


def split_verified_rows(rows, expected_ids, bundle_id, partition):
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected_ids):
        raise ValueError("S4 records must contain exactly the frozen B image IDs")
    if any(row.get("bundle_id") != bundle_id for row in rows):
        raise ValueError("S4 records do not match the frozen bundle")
    # S4 calibrated on all B; the deterministic split below is for Retell
    # development diagnostics, not an independent Check evaluation.
    fit, cal = [], []
    for row in rows:
        part = partition(row["id"])
        if part not in ("fit", "cal"):
            raise ValueError(f"Invalid partition for {row['id']}")
        (fit if part == "fit" else cal).append(row)
    if not fit or not cal:
        raise ValueError("Empty B_fit or B_cal")
    return fit, cal
