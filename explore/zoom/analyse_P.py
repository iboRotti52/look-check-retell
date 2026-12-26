"""Test P (PLAN.md): does a closer look at a box raise a right word over its hardest absent rival? CPU."""
import pickle
import sys
import types

import numpy as np

from zoom import OUT, CLASSES, P, Vocabulary, cache, claims, data
from lcr.region_evidence import GROUP
from transformers import BlipProcessor
from lcr import config

cap = types.SimpleNamespace(tok=BlipProcessor.from_pretrained(config.BLIP_NAME).tokenizer); voc = Vocabulary(cap)
VIEWS, READ = ("look", "ctrl", "other", "det", "whole"), ("joint", "crop", "neutral")
rng = np.random.default_rng(415); res = {}


def margins(d):
    present = claims.reference_classes(data.references(d["id"]))
    base = d["lp"]["full/draft"]
    riv = [j for j, c in enumerate(CLASSES) if GROUP[c] == GROUP[d["cls"]] and c not in present and c != d["cls"] and voc.of[j] != d["token"]]
    if not riv:
        return None
    cols = np.searchsorted(voc.tokens, voc.of[riv]) + 1
    k = cols[np.argmax(base[cols])]
    return CLASSES[riv[int(np.argmax(base[cols]))]], {v: float(x[0] - x[k]) for v, x in d["lp"].items()}


def ci(x):
    x = x[np.isfinite(x)]
    b = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    return f"{x.mean():+.3f} [{np.quantile(b, .025):+.3f}, {np.quantile(b, .975):+.3f}] n={len(x)}"


for m in ("1.2", "2.0"):
    D = pickle.load(open(OUT / f"pilot_P_{m}.pkl", "rb")); M = [(d, *q) for d in D if (q := margins(d))]
    images = len({d["id"] for d, *_ in M})
    G = {k: np.array([q.get(k, np.nan) for _, _, q in M]) for k in ["full/draft", "full/neutral"] + [f"{v}/{r}" for v in VIEWS for r in READ]}
    area, ov = np.array([d["area"] for d, *_ in M]), np.array([d["overlap"] for d, *_ in M])
    print(f"\n== margin {m}: {len(M)} claims, {images} images; median crop zoom {np.median([d['zoom'] for d in D]):.2f}; median overlap look/ctrl {np.median(ov):.2f}")
    print("2AFC accuracy  full/draft %.3f  full/neutral %.3f" % tuple((G[k] > 0).mean() for k in ("full/draft", "full/neutral")))
    for r in READ:
        ref = G["full/neutral" if r == "neutral" else "full/draft"]
        print(r, " acc", {v: round(float((G[f"{v}/{r}"][np.isfinite(G[f"{v}/{r}"])] > 0).mean()), 3) for v in VIEWS})
        print("   gain over full:", {v: ci(G[f"{v}/{r}"] - ref) for v in VIEWS})
        for v in ("ctrl", "other", "det", "whole"):
            print(f"   look - {v}: {ci(G[f'look/{r}'] - G[f'{v}/{r}'])}")
        s = (area < .15)
        print(f"   small boxes (<15%): look - full {ci((G[f'look/{r}'] - ref)[s])}; look - ctrl {ci((G[f'look/{r}'] - G[f'ctrl/{r}'])[s])}; look - det {ci((G[f'look/{r}'] - G[f'det/{r}'])[s])}")
