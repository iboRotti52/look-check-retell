"""How well does an eye know the actions that a judge called wrong in random Flickr8k captions?   python action_faults.py  CPU
Captions of the two random fault rounds; an eye's answer for a caption: the least believed of its judged verbs."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "")]
import exam_judge as J  # noqa: E402
import verb_system as VS  # noqa: E402
from lcr import cache, coco, config  # noqa: E402

coco.register(); new = config.CACHE / "learned/own/words/tag_validation.npz"; C0 = config.CACHE; J.source(True); eyes = dict(now=VS.Eye("validation"))
if new.exists():
    now = config.CACHE; VS.config = type("C", (), dict(CACHE=C0)); eyes["continued"] = VS.Eye("validation", "own/words"); VS.config = config
Q = {}
for t in ("all_rehearse_flickr_beam_faults", "old_random_rehearse_flickr_beam_faults"):
    K, L = json.loads((ROOT / f"output/judge/{t}/key.json").read_text())["items"], json.loads((ROOT / f"output/judge/{t}_view/labels.json").read_text())
    for m, k in enumerate(K):
        for x, text in k["printed"].items():
            Q.setdefault((k["id"], text), L[str(m + 1)][x]["action"] > 0)
for name, e in eyes.items():
    A = {q: min((p for a in VS.W.actions(q[1]) if (p := e.true(q[0], a["lemma"])) is not None), default=None) for q in Q}; s, y = (np.array(x) for x in zip(*[(1 - p, Q[q]) for q, p in A.items() if p is not None])); a = np.mean(s[y][:, None] > s[~y][None]) + .5 * np.mean(s[y][:, None] == s[~y][None])
    print(name, "| captions", len(Q), "wrong action", sum(Q.values()), "| with a judged verb", len(s), "of them wrong", int(y.sum()), "| AUROC", round(float(a), 3), "| below .2: wrong", int((y & (s > .8)).sum()), "fine", int((~y & (s > .8)).sum()))
    if name == list(eyes)[-1]:
        [print("  ", round(p, 2) if p is not None else "no verb asked", q[1]) for q, p in sorted(A.items(), key=lambda t: (t[1] is None, t[1])) if Q[q]]
