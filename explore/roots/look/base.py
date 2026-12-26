"""One table of every COCO word in the cocofit drafts (beam, n1, n2): the eye's belief, Look's three places, human boxes, region eye at Look's place. CPU -> scratch table.pkl

    python explore/roots/look/base.py
"""
import collections
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT / p) for p in ("explore/learned", "explore/combined", "explore/evidence", "explore/zoom", "", "scripts")]
from human_gate import coco_object  # noqa: E402
from look_referent import human_boxes  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

TMP = Path("/private/tmp/claude-501/s/657790406388/scratchpad/look"); SRC = dict(beam="", n1="-n1", n2="-n2")
coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt")


def both(A, B):
    A, B = np.asarray(A, np.float32).reshape(-1, 4), np.asarray(B, np.float32).reshape(-1, 4); lt, rb = np.maximum(A[:, None, :2], B[None, :, :2]), np.minimum(A[:, None, 2:], B[None, :, 2:]); return np.clip(rb - lt, 0, None).prod(-1), (A[:, 2:] - A[:, :2]).prod(-1)[:, None], (B[:, 2:] - B[:, :2]).prod(-1)[None]


def iou(A, B):
    i, a, b = both(A, B); return i / (a + b - i + 1e-9)


def cover(A, B):
    """Share of box B that lies in box A."""
    i, _, b = both(A, B); return i / (b + 1e-9)


def table():
    return pickle.load(open(TMP / "table.pkl", "rb"))


def main():
    H, sup, _ = human_boxes(metric); bel = cache.load_json(ROOT / "explore/learned/seeing_belief.json"); T, D = [], {}
    for n in range(3):
        z = np.load(config.CACHE / f"learned/tag_cocofit{n}.npz"); names = list(map(str, z["names"])); eye = dict(zip(map(str, z["ids"]), 1 / (1 + np.exp(-(bel["w"] * z["logits"] + bel["b"])))))
        q = np.load(config.CACHE / f"learned/probe_own_cocofit{n}.npz"); rn = list(map(str, q["names"])); row = {str(i): k for k, i in enumerate(q["ids"])}; B, S = q["box"].astype(np.float32), q["eye"].astype(np.float32); tags = [*rn, "background"]
        for src, tail in SRC.items():
            for r in cache.load_json(config.CACHE / f"pipeline/A_cocofit{n}{tail}_lcr4.json"):
                i = r["id"]; m = coco.row(i); truth = metric.ground_truth(m["objects"], m["captions"]); k = row[i]; ok = np.isfinite(S[k]).all(1); b, s = B[k][ok], np.exp(S[k][ok]); s = s / s.sum(1, keepdims=True)
                D[src, i] = dict(draft=r["draft"], truth=truth, eye=dict(zip(names, map(float, eye[i]))), human=H[m["image_id"]], refs=m["captions"], file=m["file"])
                for c in r["claims"]:
                    o = coco_object(r["draft"], c, metric)
                    if o is None or o == "orange" or o not in names:
                        continue
                    reg = c["rec_att"].get("regions") or []; at3 = at1 = None
                    if reg:
                        at = iou([g["box"] for g in reg], b).argmax(1); w = np.array([g.get("attention_weight", 1.) for g in reg]); w = w / w.sum(); at3, at1 = (w[:, None] * s[at]).sum(0), s[at[0]]
                    T.append(dict(id=i, src=src, cls=c["cls"], o=o, word=c["word"], pos=c["pos"], right=o in truth, p=float(eye[i][names.index(o)]), reg=[(g["box"], g["excess"], g.get("attention_weight", 1.)) for g in reg], entropy=c.get("att_entropy"), at3=at3 if at3 is None else dict(zip(tags, map(float, at3))), at1=at1 if at1 is None else dict(zip(tags, map(float, at1))), det=b[s[:, rn.index(o)].argmax()].tolist(), regmax=float(s[:, rn.index(o)].max()), sup=sup.get(o)))
    pickle.dump((T, D, sup), open(TMP / "table.pkl", "wb")); print(len(T), sorted(collections.Counter((t["src"], "right" if t["right"] else "wrong", "place" if t["reg"] else "no place") for t in T).items())); print("person", sum(t["o"] == "person" for t in T))


if __name__ == "__main__":
    main()
