"""Drop-in for lcr_rows.rows: the same system, but among the believed candidates Retell takes the caption that people would most likely say. CPU, no label, no new GPU step: the candidates and their log-probabilities are in sys_<stem>.json, the word eye in rival/tag_<images>.npz.

    python say.py idf                 # once: say_idf.json from cocofit (no label); freeze it
    python say.py texts               # cocodev beam + GIT -> tmp/doubted_texts_dev.json for the blind judge
rows(stem): LCR's rows plus say, say_no_look (Look's rewrite left out), say_elsewhere (another place instead of Look's), say_no_eye (captioner's probability alone).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/roots/eylem_sayi"), str(ROOT / "explore/learned")]
import lcr_rows as R  # noqa: E402
import spelling  # noqa: E402
import verb_system as VS  # noqa: E402
import wordeye as M  # noqa: E402
import words as W  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

Y, LOW, SHORT = R.Y, VS.LOW, 5


def idf():
    z = [np.load(config.CACHE / f"learned/rival/tag_cocofit{k}.npz") for k in range(3)]; m = np.mean(np.concatenate([1 / (1 + np.exp(-x["logits"].astype(np.float64))) for x in z]), 0); return {str(n): -math.log(max(p, 1e-4)) for n, p in zip(z[0]["names"], m) if n[0] != "?"}


def fit(text, use, weight):
    """Expected overlap of a caption with a human one: sum idf^2 use / length of its idf vector. use: {word: share of people who write it}; an unknown word counts as never used."""
    ws = [w for w in dict.fromkeys(M.re.findall(r"[a-z]+", text)) if w not in M.FUNCTION]; top = max(weight.values()); a = np.array([weight.get(w, top) for w in ws]); return float(sum(x * x * use.get(w, 0.) for x, w in zip(a, ws)) / math.sqrt((a * a).sum())) if ws else 0.


def choose(pool, ok, use, weight):
    """The believed candidate with the largest log(fit + .05) + log-probability; None if none passes."""
    T = [t for t in pool if ok(t)]; return max(T, key=lambda t: (math.log(fit(t, use, weight) + .05) if use is not None else 0) + pool[t]) if T else None


def rows(stem, weight=None):
    weight = weight or cache.load_json(HERE / "say_idf.json"); images = stem.split("-")[0]; out = R.rows(stem); D = cache.load_json(Y.OUT / f"sys_{stem}.json"); eye, metric, B, real = VS.Eye(images), chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), Y.E.belief(), spelling.lexicon(); C = Y.C
    z = np.load(config.CACHE / "learned" / f"tag_{images}.npz"); seen = {str(i): dict(zip(map(str, z["names"]), map(float, v))) for i, v in zip(z["ids"], z["logits"])}; memo = {}; said = lambda t: memo.setdefault(t, set(metric.mentions(t)) - {"orange"}); new = {a: dict(out["system"]) for a in ("say", "say_no_look", "say_elsewhere", "say_no_eye")}
    for i, v in D["doubted"].items():
        home, use = C.words(out["words"][i]), {n: float(eye.p[i][k]) for n, k in eye.at.items() if n[0] != "?"}
        ok = lambda t: t and t != home and v["word"] not in said(t) and not C.broken(t, home) and spelling.broken(t, real) is None and len(t.split()) >= SHORT and all(B(seen[i][o]) >= .5 for o in said(t)) and all((p := eye.true(i, a["lemma"])) is None or p >= LOW for a in W.actions(t))
        e = v["edits"]; edits = lambda *K: {e[k]: v["lp"][e[k]] for k in K if e[k]}
        for a, K, u in (("say", ("re_look", "cut"), use), ("say_no_look", ("cut",), use), ("say_elsewhere", ("re_else", "cut"), use), ("say_no_eye", ("re_look", "cut"), None)):
            new[a][i] = choose(v["pool"] | edits(*K), ok, u, weight) or out["system"][i]
    return out | new


if __name__ == "__main__":
    coco.register()
    if sys.argv[1] == "idf":
        cache.save_json(idf(), HERE / "say_idf.json")
    else:
        T = {}
        for s in ("cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git"):
            q = rows(s); raw = {r["id"]: r["draft"] for r in cache.load_json(Y.P / f"A_{s}_lcr4.json")}; T |= {f"{'GIT' if '-' in s else 'beam'}|{i}": dict(B0=Y.C.words(raw[i]), LCR=Y.C.words(q["system"][i]), say=Y.C.words(t)) for i, t in q["say"].items() if Y.C.words(t) != Y.C.words(q["system"][i])}
        cache.save_json(T, HERE / "tmp/doubted_texts_dev.json"); print(len(T), "captions")
