"""Rewrite data/cache/pipeline/A_B_lcr4.json with the FROZEN S4 bundle after a display-only fix to
RegionChecker.record (2026-11-19: evidence box and s_alt now belong to the decision, docs/CHECK_S4.md).

No refit: results/lcr_check4_bundle.json is loaded as it is and every record is regenerated through
scripts/45's own generate_records. The script refuses to write on any categorical decision/candidate identity drift or nontrivial numeric drift.
Small absolute floating-point drift (score/weights only) is reported separately; only the
shown box (region/box/excess) and the replace-score display (s_alt, new s_alt_pooled) may change. B only.

    python scripts/48_rewrite_lcr4_records.py              # dry run: report what would change
    python scripts/48_rewrite_lcr4_records.py --overwrite  # old file kept in data/cache/pipeline/archive/
Then: python scripts/39_verify_lcr.py --live
"""
import argparse
import importlib
import shutil

import numpy as np

import _common  # noqa: F401
from lcr import cache, config, record_migration as migration
from lcr import region_evidence as re

P = config.CACHE / "pipeline"
ARCHIVE = P / "archive" / "pre_witness_fix"
s45 = importlib.import_module("45_check_s4")


def compare(stored, new):
    """Compatibility wrapper for the original strict decision-change test."""
    report = migration.compare_records(stored, new)
    if not report["decisions_identical"]:
        raise RuntimeError(f"decision field changed: {report['blocking_fields']}")
    from collections import Counter
    return Counter(report["changed_display_fields"]), report["examples"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true", help="write A_B_lcr4.json (old file archived first)")
    a = ap.parse_args()
    checker = re.RegionChecker.load(re.CHECK4_BUNDLE_PATH)
    record_path = P / "A_B_lcr4.json"
    before_sha = migration.file_sha256(record_path)
    stored = cache.load_json(record_path)
    assert all(r["id"].startswith("train_") and r["bundle_id"] == checker.bundle["id"] for r in stored)
    rows = cache.load_json(P / "A_B_look4.json")
    maps = np.load(P / "A_B_look4.maps.npz")
    new = s45.generate_records(checker, rows, maps, cache.OwlCache("train"), checker.queries)
    if migration.file_sha256(record_path) != before_sha:
        raise RuntimeError("S4 records changed during replay")
    report = dict(bundle_id=checker.bundle["id"], claims=sum(len(r["claims"]) for r in stored),
                  before_sha256=before_sha, written=False)
    report.update(migration.compare_records(stored, new))
    attempt_path = config.RESULTS / "lcr4_witness_rewrite_attempt.json"
    cache.save_json(report, attempt_path)
    if not report["decisions_identical"]:
        raise RuntimeError(f"S4 decision drift; records unchanged. See {attempt_path}: {report['blocking_fields']}")
    if a.overwrite:
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        if (ARCHIVE / "A_B_lcr4.json").exists():
            raise FileExistsError(f"{ARCHIVE / 'A_B_lcr4.json'} exists; move it before rewriting again")
        shutil.copyfile(P / "A_B_lcr4.json", ARCHIVE / "A_B_lcr4.json")
        tmp = record_path.with_suffix(".tmp.json")
        cache.save_json(new, tmp)
        tmp.replace(record_path)
        report.update(written=True, records_sha256=migration.file_sha256(record_path))
    if a.overwrite:
        cache.save_json(report, config.RESULTS / "lcr4_witness_rewrite.json")
    cache.save_json(report, attempt_path)
    print({k: v for k, v in report.items() if k not in ("examples", "blocking_examples")})


if __name__ == "__main__":
    main()
