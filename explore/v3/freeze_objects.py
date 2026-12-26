"""Freeze of the objects-only version (protocol, "Yalnız nesneler").   python explore/v3/freeze_objects.py freeze | check"""
import datetime
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; FROZEN = ROOT / "results/v3_objects_frozen.json"
FILES = ["explore/v3/objects.py", "explore/v3/freeze_objects.py", "colab/run_v3_objects.sh", "explore/v3/placed.py", "explore/v3/freeze.py", "colab/run_v3.sh", "colab/run_v3_test.sh", "explore/v2/infill.py", "explore/v2/taught.py", "explore/learned/witness_system.py"]
digest = lambda: {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}

if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        if FROZEN.exists() or any((ROOT / f"results/{n}.json").exists() for n in ("lcr_exam_witness", "lcr_exam_coco", "v2_exam")):
            raise SystemExit("already frozen, or a test result has been read")
        FROZEN.write_text(json.dumps(dict(date=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), system="objects:union", protocol="docs/RETELL_S4_PROTOKOL.md", sha256=digest()), indent=1)); print("frozen")
    else:
        then = json.loads(FROZEN.read_text())["sha256"]; bad = [f for f, h in digest().items() if then.get(f) != h]
        if bad:
            raise SystemExit(f"changed since the freeze: {bad}")
        print("the frozen files")
