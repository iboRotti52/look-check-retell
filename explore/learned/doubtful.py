"""Images whose draft holds a word that today's gate doubts (P < 0.9 beam, < 0.6 for the more erroneous drafts) -> doubtful.json. CPU."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(ROOT), str(ROOT / "scripts")]
import learned_decide as Q  # noqa: E402
from lcr import chair, coco  # noqa: E402

coco.register(); m = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); g = json.loads((HERE.parent / "combined/gate_clean.json").read_text()); out = {}
S = [(.9, *Q.N.gated("fit", m)[:2])] + [(.6, *Q.law.doubts_fit(s, m)[:2]) for s in ("n1", "n2")] + [(.9 if s == "beam" else .6, *Q.law.doubts(s, m, g)[:2]) for s in Q.law.SOURCES]
for cut, T, p in S:
    for t, q in zip(T, p):
        if q < cut:
            out.setdefault(t["id"].split("_")[0], set()).add(t["id"])
(HERE / "doubtful.json").write_text(json.dumps({k: sorted(v) for k, v in sorted(out.items())})); print({k: len(v) for k, v in out.items()})
