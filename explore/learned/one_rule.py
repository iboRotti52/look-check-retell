"""One rule: the caption with the highest expected gain under the learned Check (protocol, "Tek kural"). CPU, after train.py.

    python explore/learned/one_rule.py fit | dev      # -> explore/learned/one_rule.json
"""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(ROOT), str(ROOT / "scripts")]
import learned_decide as Q  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

C, L, N = Q.law.C, Q.law.L, Q.N


def expected(draft, new):
    """draft, new: {object: P(right)}. Expected U of writing `new` instead; an object without a score counts as nothing."""
    return sum(1 - 2 * p for o, p in draft.items() if o not in new and p is not None) + sum(2 * p - 1 for o, p in new.items() if o not in draft and p is not None)


def choose(texts, P, draft, mentions):
    """texts: {number: caption}; P: {(number, object): P(right)}. -> the best caption; the draft wins ties."""
    has = lambda k: {o: P.get((k, o)) for o in mentions(texts[k])}; home = next(k for k, t in texts.items() if t == draft); base, best = has(home), (0., home)
    for k in texts:
        if k != home and (e := expected(base, has(k))) > best[0] + 1e-9:
            best = (e, k)
    return texts[best[1]], best[0]


def candidate_scores(prefix, shards, variant):
    Z, S = np.load(Q.D / "scores.npz"), {}
    for k in range(shards):
        for (i, n, _, o), s in zip(Z[f"cand_{prefix}{k}|key"], Z[f"cand_{prefix}{k}|{variant}"]):
            S.setdefault(i, {})[n, o] = float(s)
    return S


def main(split, variant="all"):
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair"); fit = split == "fit"; prefix, shards = ("cocofit", 3) if fit else ("cocodev", 2); seen = {}
    texts = {i: q for k in range(shards) for i, q in cache.load_json(HERE / f"candidates_{prefix}{k}.json").items()}; S = candidate_scores(prefix, shards, variant); T, p, rows = N.gated(split, metric); drafts = {i: C.words(r["draft"]) for i, r in rows.items()}; man = {i: coco.row(i) for i in drafts}
    said = lambda t: seen.setdefault(t, frozenset(metric.mentions(t))); raw = Q.scores(prefix, shards); y = np.array([t["right"] for t in T if (t["id"], "beam", t["cls"]) in raw]); Z = np.array([raw[t["id"], "beam", t["cls"]][variant] for t in T if (t["id"], "beam", t["cls"]) in raw]); I = np.array([t["id"] for t in T if (t["id"], "beam", t["cls"]) in raw])
    runs = []
    if fit:
        ids = np.unique(I); fold = {i: f for i, f in zip(ids, np.random.default_rng(415).integers(0, 5, len(ids)))}; g = np.array([fold[i] for i in I]); maps = [Q.platt(Z[g != k], y[g != k]) for k in range(5)]; to_p = lambda i, s: float(Q.G.predict(maps[fold.get(i, 0)], np.array([[s]]))[0])
    else:
        m = cache.load_json(HERE / "decision.json")["platt"][variant]; to_p = lambda i, s: float(Q.G.predict(m, np.array([[s]]))[0])
    rule, hope = dict(drafts), 0.
    for i, q in texts.items():
        if drafts[i] in q.values():
            rule[i], e = choose(q, {k: to_p(i, s) for k, s in S.get(i, {}).items()}, drafts[i], said); hope += e
    X = cache.load_json(N.OUT / "named_texts.json"); cut = {(i, c): v["text"].get("cut") for n in L.names(split) for i, q in cache.load_json(HERE.parent / "zoom/out" / f"zoom_{n}.json").items() for c, v in q.items()}
    primary = drafts | {i: C.cascade(drafts[i], T[j]["cls"], dict(X[f"{split}|{i}|{T[j]['cls']}"], cut=cut.get((i, T[j]["cls"]))), L.STEPS["untrained"]) for i, j in C.worst(T, p).items()}
    R, n = {}, len(drafts); w = np.random.default_rng(415).multinomial(n, np.full(n, 1 / n), 4000) / n; per = {}
    for name, cap in (("primary", primary), ("one rule", rule)):
        m = ev["score_captions"](cap, drafts, man, metric); s, u = m.sum(0), C.utility(m); per[name] = u; R[name] = dict(U=float(u.mean()), ci95=np.quantile(w @ u, [.025, .975]).round(3).tolist(), changed=int(s[6]), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])], CHAIR_i=float(100 * s[2] / s[1]), CIDEr=float(m[:, 0].mean())); print(split, name, R[name])
    d = per["one rule"] - per["primary"]; R["difference"] = [float(d.mean()), *np.quantile(w @ d, [.025, .975]).round(3).tolist()]; R["expected_U"] = 100 * hope / n; print("difference", R["difference"], "| the rule expected U", round(R["expected_U"], 2))
    for i in [i for i in drafts if rule[i] != drafts[i]][:40]:
        print("  ", drafts[i], "=>", rule[i])
    out = cache.load_json(HERE / "one_rule.json") if (HERE / "one_rule.json").exists() else {}; assert fit or "dev" not in out, "dev was already read"; out[split] = R; cache.save_json(out, HERE / "one_rule.json"); cache.save_json({i: dict(draft=drafts[i], primary=primary[i], rule=rule[i]) for i in drafts if len({drafts[i], primary[i], rule[i]}) > 1}, HERE / f"one_rule_{split}_texts.json")


if __name__ == "__main__":
    coco.register(); main(sys.argv[1])
