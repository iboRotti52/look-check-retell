"""Present final captions of all stored cocodev stems -> tmp/finals.json (own process: two folders have a signals.py)."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "explore/learned"), str(ROOT / "explore/combined")]
import lcr_rows
O = {}
for s in ("cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git"):
    R = lcr_rows.rows(s); O[s] = dict(system=R["system"], words=R["words"] if "words" in R else {}); print(s, len(R["system"]), list(R))
json.dump(O, open(HERE / "tmp/finals.json", "w"))
