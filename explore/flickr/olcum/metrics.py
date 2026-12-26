"""The full COCO caption toolkit on every Flickr8k validation row (METEOR and SPICE need Java; the Mac has none).

    python explore/flickr/olcum/metrics.py      # out/texts.json and data/cache/pipeline/retell_eval_validation_*.json -> out/metrics.json
"""
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT)]
from pycocoevalcap.bleu.bleu import Bleu  # noqa: E402
from pycocoevalcap.cider.cider import Cider  # noqa: E402
from pycocoevalcap.meteor.meteor import Meteor  # noqa: E402
from pycocoevalcap.rouge.rouge import Rouge  # noqa: E402
from pycocoevalcap.spice.spice import Spice  # noqa: E402
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer  # noqa: E402

from lcr import cache, claims, config, data  # noqa: E402

T = cache.load_json(HERE / "out/texts.json"); ids = sorted(T); say = lambda t: " ".join(claims.words(" ".join(claims.words(t)))); CAPS = {a: {i: say(T[i][a]) for i in ids} for a in ("B0", "LCR", "no_action")}
for n, f in (("B0+", "b0plus_s4c_lcr4"), ("CEM+", "ours_cemplus_lcr4"), ("CEM+@masked", "ours_cemplus_lcr4@masked")):
    p = config.CACHE / f"pipeline/retell_eval_validation_{f}.json"
    if p.exists():
        c = cache.load_json(p)["captions"]; CAPS[n] = {i: say(c[i]) for i in ids}
java = bool(shutil.which("java")) and "--no-java" not in sys.argv; tok = (lambda d: PTBTokenizer().tokenize({k: [{"caption": t} for t in v] for k, v in d.items()})) if java else (lambda d: {k: [say(t) for t in v] for k, v in d.items()})
gts = tok({i: data.references(i) for i in ids}); W = np.random.default_rng(415).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 2000) / len(ids); out, per = {}, {}
for a, c in CAPS.items():
    res = tok({i: [c[i]] for i in ids}); b = Bleu(4).compute_score(gts, res, verbose=0)[0]; r, q = dict(BLEU1=100 * b[0], BLEU4=100 * b[3], tokenizer="PTB" if java else "claims.words"), {}; order = list(gts)
    q["CIDEr"], q["ROUGE"] = np.array(Cider().compute_score(gts, res)[1]), 100 * np.array(Rouge().compute_score(gts, res)[1])
    if java:
        for n, m in (("METEOR", Meteor), ("SPICE", Spice)):
            try:
                whole, one = m().compute_score(gts, res); r[n] = 100 * float(whole); q[n] = 100 * np.array([o["All"]["f"] for o in one] if n == "SPICE" else one)
            except Exception as e:  # SPICE downloads its parser; the other scores must survive
                r[n + "_error"] = repr(e)[:300]
    per[a] = q
    for n, v in q.items():
        d = v - per["B0"].get(n, np.full(len(v), np.nan)); r.setdefault(n, float(v.mean())); r[n + "_minus_draft"] = [float(d.mean()), *np.quantile(W @ d, [.025, .975]).tolist()]
    out[a] = r; print(a, r, flush=True); cache.save_json(out, HERE / "out/metrics.json")
