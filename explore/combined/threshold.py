"""Does the gain rule put the threshold in the right place? (protocol, "Eşiği kazanç kuralından çıkarmak") CPU, after threshold_write.py -> threshold.json

    python explore/combined/threshold.py fit | dev      # dev decides: the four drafts together
"""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import retell as R  # noqa: E402
import law  # noqa: E402
import threshold_write as W  # noqa: E402
from human_gate import coco_object  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

N, C, L = law.N, R.C, law.L


def beam_texts(split, metric, gate, drafts):
    """The three edits of a beam claim from stored rewrites and draws."""
    D, lp, cl, Z = np.load(config.CACHE / "learned" / "draws_scalars.npz"), {}, {}, {}
    for s in law.shards(split):
        d = cache.load_json(config.CACHE / "learned" / f"draws_{s}.json"); num = {i: list(q) for i, q in d.items()}; lp |= {i: {C.words(t): v for t, v in q.items()} for i, q in d.items()}
        for (i, k, _, o), v in zip(D[f"{s}|key"], D[f"{s}|scalars"]):
            cl.setdefault(i, []).append((C.words(num[i][int(k)]), o, v[0], v[1], v[2]))
    for n in L.names(split):
        for f, g in ((N.E / "zoom/out" / f"zoom_{n}.json", lambda v: v["text"]), (HERE / "out" / f"zoomed_{n}.json", lambda v: v)):
            for i, q in (cache.load_json(f) if f.exists() else {}).items():
                for c, v in q.items():
                    Z.setdefault((i, c), {}).update({k: t for k, t in g(v).items() if t})
    seen = {}; said = lambda t: seen.setdefault(t, frozenset(metric.mentions(t)))

    def get(i, c):
        t = dict(Z.get((i, c), {})); t["retell"] = R.choose(sorted(lp[i]), cl.get(i, []), drafts[i], coco_object(drafts[i], dict(cls=c), metric), said, lp[i], gate)["retell"] if i in lp else ""; return t
    return get


def main(split):
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = runpy.run_path(str(config.ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair"); gate = cache.load_json(HERE / "gate_clean.json"); X = cache.load_json(HERE / "out" / f"slice_{split}.json"); res, D, texts = dict(threshold=W.edge()), {}, {}
    for src in ("beam", "n1", "n2") if split == "fit" else law.SOURCES:
        T, p, rows = (N.gated("fit", metric) if src == "beam" else law.doubts_fit(src, metric)) if split == "fit" else law.doubts(src, metric, gate); drafts = {i: C.words(r["draft"]) for i, r in rows.items()}; todo = W.slice_of(T, np.asarray(p), .5, W.edge())
        get = beam_texts(split, metric, gate, drafts) if src == "beam" else lambda i, c, s=src: X[f"{s}|{i}|{c}"]; cap = {i: C.words(C.cascade(drafts[i], T[j]["cls"], get(i, T[j]["cls"]), law.STEPS)) for i, j in todo.items()}
        m = ev["score_captions"](cap, {i: drafts[i] for i in cap}, {i: coco.row(i) for i in cap}, metric); u = C.utility(m); s = m.sum(0); at = dict(zip(cap, u))
        for i in drafts:
            D.setdefault(i, []).append(at.get(i, 0.))
        res[src] = dict(claims=len(cap), wrong=int(sum(not T[j]["right"] for j in todo.values())), U=float(u.sum() / len(drafts)), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])]); print(split, src, res[src])
        texts |= {f"{src}|{i}": dict(draft=drafts[i], primary=cap[i], cascade=cap[i], retold=cap[i], right=bool(T[todo[i]]["right"])) for i in cap if cap[i] != drafts[i]}
    v = np.array([np.mean(q) for q in D.values()]); n = len(v); w = np.random.default_rng(415).multinomial(n, np.full(n, 1 / n), 4000) / n; res["pooled"] = [float(v.mean()), *np.quantile(w @ v, [.025, .975]).round(3).tolist()]; res["passes"] = res["pooled"][1] > 0; print(split, "pooled gain of the slice", res["pooled"], "passes:", res["passes"])
    old = cache.load_json(HERE / "threshold.json") if (HERE / "threshold.json").exists() else {}; cache.save_json(old | {split: res}, HERE / "threshold.json"); cache.save_json(texts, HERE / f"threshold_{split}_texts.json")


if __name__ == "__main__":
    main(sys.argv[1])
