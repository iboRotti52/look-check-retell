"""Stored records of the finished system for one caption: what was asked, what was believed, what was repaired. CPU, no label.
The Flickr8k validation records come from the rehearsal folder (output/reh_exam)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "explore/learned"), str(ROOT / "explore/combined")]
import verb_system as VS  # noqa: E402
import eye_system as Y  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

coco.register(); METRIC = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); B = Y.E.belief(); REH = ROOT / "output/reh_exam"
place = lambda *p: next((q for r in (ROOT, REH) if (q := r.joinpath(*p)).exists()), None)
_sys, _verb, _tag, _eye = {}, {}, {}, {}


def sysrec(stem): return _sys.setdefault(stem, cache.load_json(place("explore/combined/out", f"sys_{stem}.json"))) if stem not in _sys else _sys[stem]
def verbrec(stem): return _verb.setdefault(stem, cache.load_json(place("explore/combined/out", f"verb_{stem}.json"))) if stem not in _verb else _verb[stem]


def tags(images):
    if images not in _tag:
        z = np.load(place("data/cache/learned", f"tag_{images}.npz")); n = list(map(str, z["names"])); _tag[images] = {str(i): dict(zip(n, map(float, v))) for i, v in zip(z["ids"], z["logits"])}
    return _tag[images]


def eye(images):
    if images not in _eye:
        p = place("data/cache/learned/rival", f"tag_{images}.npz")
        if p is None:
            _eye[images] = None
        else:
            keep = VS.config; import types; VS.config = types.SimpleNamespace(CACHE=p.parents[2]); _eye[images] = VS.Eye(images); VS.config = keep
    return _eye[images]


def objects(images, i, text):
    return {o: round(B(tags(images)[i][o]), 3) for o in sorted(METRIC.mentions(text))}


def verbs(images, i, text):
    """{verb: (belief, best rival, its belief)}; None: the eye has no question for it."""
    e = eye(images); out = {}
    for a in VS.W.actions(text):
        p = e and e.true(i, a["lemma"]); r = sorted(((e.true(i, u), u) for u in VS.V.rivals(a["lemma"]) if f"?{u}" in e.at), reverse=True)[:2] if e else []
        out[a["lemma"]] = None if p is None else (round(p, 3), [(u, round(q, 2), round(e.used(i, u), 2)) for q, u in r])
    return out


def path(stem, i):
    """Which step changed the caption, with its record."""
    s = sysrec(stem); v = verbrec(stem)
    if i in s["doubted"]:
        d = s["doubted"][i]; t = d["text"]["system"]; how = next((k for k in ("re_look", "cut") if d["edits"][k] == t), "own" if t in (d["pool"] or {}) else "none"); return dict(step="object", word=d["word"], p=round(d["p"], 3), how=how, spelt=i in s["spelt"])
    if i in v:
        d = v[i]; return dict(step="verb", word=d["word"], p=round(d["p"], 3), rivals=d["rivals"], tell=d["tell"], spelt=i in s["spelt"])
    return dict(step="word") if i in s["spelt"] else dict(step="none")
