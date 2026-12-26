"""H6 on Flickr8k validation: Look's place against the detector's own box, both scored with the human boxes of Flickr30k Entities (IoU >= 0.5). Present records. CPU.

    .venv/bin/python explore/flickr/olcum/h6.py      # -> out/h6.json
Only claims whose class people boxed count: a claim about a thing that is not there has no right place. Look's final box is refined by SAM; "same_box_pool" is the detector proposal it was scored on, so that only the choice of the place differs.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT)]
from lcr import cache, config, grounding  # noqa: E402
from lcr.look import iou  # noqa: E402

rows = []
for n, r in enumerate(cache.load_json(config.CACHE / "pipeline/A_validation_lcr4.json")):
    gt = grounding.class_boxes(r["id"])
    for c in r["claims"]:
        if c["cls"] in gt:
            hit = lambda k, f="box": float((b := (c.get(k) or {}).get(f, (c.get(k) or {}).get("box"))) is not None and iou(np.array(b, np.float32), gt[c["cls"]]).max() >= .5); rows.append((n, c["kind"], hit("rec_att"), hit("rec_det"), hit("rec_att", "score_box")))
g, kind = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]); x = np.array([r[2:] for r in rows]); W = np.random.default_rng(415).multinomial(1000, np.full(1000, .001), 2000)[:, g]; out = {}
for name, m in (("all", kind != ""), *((k, kind == k) for k in ("person", "thing", "stuff"))):
    w = W * m; band = lambda d: [round(100 * float(d[m].mean()), 1), *np.quantile(100 * (w @ d) / w.sum(1), [.025, .975]).round(1).tolist()]; out[name] = dict(claims=int(m.sum()), look=round(100 * float(x[m, 0].mean()), 1), detector=round(100 * float(x[m, 1].mean()), 1), look_minus_detector=band(x[:, 0] - x[:, 1]), look_same_box_pool=round(100 * float(x[m, 2].mean()), 1), look_same_box_pool_minus_detector=band(x[:, 2] - x[:, 1])); print(name, out[name])
cache.save_json(out, HERE / "out/h6.json")
