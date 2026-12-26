"""Retelling: the captioner's own caption that Check believes most (protocol, "Yeniden anlatma"). CPU -> explore/learned/retell_again.json

    python explore/learned/retell_again.py fit [gate|learned]      # cocofit: beam, n1, n2 drafts
    python explore/learned/retell_again.py dev [gate|learned]      # once
"""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(ROOT), str(ROOT / "scripts"), str(HERE.parent / "evidence")]
import learned_decide as Q  # noqa: E402
import one_rule as O  # noqa: E402
from lcr import cache, chair, coco  # noqa: E402

C, L, N, D = Q.law.C, Q.law.L, Q.N, Q.D


def beliefs(claims):
    """claims: [(object, logit)] over all captions of one image. -> {object: P(right)} from the mean logit."""
    S = {}
    for o, s in claims:
        S.setdefault(o, []).append(s)
    return {o: float(1 / (1 + np.exp(-np.mean(s)))) for o, s in S.items()}


def pick(texts, P, draft, said, lp):
    """The caption with the highest expected U against the draft; ties go to the most probable caption. The draft may win."""
    home = said(draft); E = {t: O.expected({o: P.get(o) for o in home}, {o: P.get(o) for o in said(t)}) for t in texts}; E[draft] = 0.
    top = max(E.values()); return draft if top <= 1e-9 else max((t for t in E if E[t] > top - 1e-9), key=lambda t: lp.get(t, -9.))


def consistent(texts, P, draft, said, lp):
    """The captioner's most probable caption in which Check believes every object; the draft if there is none."""
    free = [t for t in texts if t != draft and all(P.get(o, 1.) >= .5 for o in said(t))]; return max(free, key=lambda t: lp.get(t, -9.)) if free else draft


def main(split, by="gate"):
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair"); fit = split == "fit"; names = [f"{'cocofit' if fit else 'cocodev'}{k}" for k in range(3 if fit else 2)]; seen = {}; said = lambda t: seen.setdefault(t, frozenset(metric.mentions(t)))
    gate = cache.load_json(ROOT / "explore/combined/gate_clean.json"); Tb, pb, rows = N.gated("fit", metric) if fit else Q.law.doubts("beam", metric, gate); X = np.array([[t[f] for f in G_.BASE] for t in Tb], float); y = np.array([t["right"] for t in Tb]); I = np.array([t["id"] for t in Tb]); ids = np.unique(I); fold = {i: f for i, f in zip(ids, np.random.default_rng(415).integers(0, 5, len(ids)))}
    raw = Q.scores("cocofit" if fit else "cocodev", len(names)) if by == "learned" else None
    # one logit per claim, never from a model fitted on that image's labels
    if by == "gate":
        maps = [G_.fit(X[[fold[i] != k for i in I]], y[[fold[i] != k for i in I]], np.zeros(sum(fold[i] != k for i in I), int), [0]) for k in range(5)] if fit else [gate] * 5
        to = lambda i, scal, s: lo(G_.predict(maps[fold.get(i, 0)], np.array([[scal[0], scal[1]]]))[0])
    else:
        k_ = [j for j, i in enumerate(I) if (i, "beam", Tb[j]["cls"]) in raw]; z = np.array([raw[I[j], "beam", Tb[j]["cls"]]["all"] for j in k_]); yy, ii = y[k_], I[k_]
        maps = [Q.platt(z[[fold[i] != k for i in ii]], yy[[fold[i] != k for i in ii]]) for k in range(5)] if fit else [cache.load_json(HERE / "decision.json")["platt"]["all"]] * 5
        to = lambda i, scal, s: lo(G_.predict(maps[fold.get(i, 0)], np.array([[s]]))[0])
    A, B, claims, lp, weak = {}, {}, {}, {}, {}; Z = np.load(D / "scores.npz") if by == "learned" else None; exact = cache.load_json(D / "veto.json") if (D / "veto.json").exists() else {}; W = np.load(D / "draws_scalars.npz")
    for n in names:
        for i, q in cache.load_json(D / f"draws_{n}.json").items():
            lp[i] = {C.words(t): v for t, v in q.items()}; B[i] = sorted({C.words(t) for t in q})
        for i, q in cache.load_json(HERE / f"candidates_{n}.json").items():
            A[i] = sorted(set(q.values()))
        for tag in ("draws_", "") if by == "learned" else ("draws_",):
            pre = f"cand_{tag}{n}"; key = Z[f"{pre}|key"] if by == "learned" else W[f"{n}|key"]
            if key is None or not len(key):
                continue
            scal = Z[f"{pre}|scalars"] if by == "learned" else W[f"{n}|scalars"]; s = Z[f"{pre}|all"] if by == "learned" else np.zeros(len(key))
            texts_of = cache.load_json(HERE / f"candidates_{tag}{n}.json")
            for (i, num, c_, o), v, u in zip(key, scal, s):
                m0 = exact.get(i, {}).get(c_, v[0])                     # the gate's own margin (whole image); v[0] is the one at Look's place
                if m0 is None:
                    continue
                t = C.words(texts_of[i][num]); weak[i, t] = min(weak.get((i, t), 0.), float(v[2]))          # least confident object word of this caption
                claims.setdefault(i, []).append((o, to(i, [m0, v[1]], u)))
    rng, out, per, law_texts = np.random.default_rng(415), {}, {}, {}
    for src in ("beam", "n1", "n2") if fit else Q.law.SOURCES:
        T, p, R = (Tb, pb, rows) if src == "beam" else (Q.law.doubts_fit(src, metric) if fit else Q.law.doubts(src, metric, gate)); drafts = {i: C.words(r["draft"]) for i, r in R.items()}; man = {i: coco.row(i) for i in drafts}
        prim = primary(split, src, T, p, drafts)
        if by == "learned":
            p = np.array([G_.predict(maps[fold.get(t["id"], 0)], np.array([[raw[t["id"], src, t["cls"]]["all"]]]))[0] if (t["id"], src, t["cls"]) in raw else 1. for t in T])
        todo = C.worst(T, p); cut = {i: T[j] | {"obj": named(drafts[i], T[j]["cls"], metric)} for i, j in todo.items() if i in B}; miss = len(todo) - len(cut); arms = {k: dict(drafts) for k in ("A", "B", "A+B", "consistent", "likely", "tlc", "random", "primary", "cascade")}
        for i, t in cut.items():
            P = beliefs(claims.get(i, [])); ok = lambda S: [x for x in S if not C.broken(x, drafts[i])]; b, a = ok(B[i]), ok(A.get(i, ())) if src == "beam" else []
            for k, S in (("A", a), ("B", b), ("A+B", [*a, *b])):
                arms[k][i] = pick(S, P, drafts[i], said, lp[i])
            o = {x for x in said(drafts[i]) if P.get(x, 1.) < .5} or {t.get("obj")}; free = [x for x in b if not o & said(x)]; arms["consistent"][i] = consistent(b, P | {o0: 0. for o0 in [t.get("obj")]}, drafts[i], said, lp[i]); arms["likely"][i] = max(free, key=lambda x: lp[i].get(x, -9.)) if free else drafts[i]; arms["tlc"][i] = max([drafts[i], *b], key=lambda x: (weak.get((i, x), -9.), lp[i].get(x, -9.))); arms["random"][i] = b[rng.integers(len(b))] if b else drafts[i]
        arms["primary"] = prim; arms["cascade"] = {i: arms["consistent"][i] if i in cut and prim[i] == drafts[i] else prim[i] for i in drafts}; n = len(drafts); w = np.random.default_rng(415).multinomial(n, np.full(n, 1 / n), 4000) / n; order = sorted(drafts); print(f"{src}: {n} images, {len(todo)} doubted, {miss} without draws")
        for k, cap in arms.items():
            m = ev["score_captions"]({i: cap[i] for i in order}, {i: drafts[i] for i in order}, {i: man[i] for i in order}, metric); s, u = m.sum(0), C.utility(m); per[src, k] = dict(zip(order, zip(u, 100 * (m[:, 7] - m[:, 8]))))
            out[f"{src}|{k}"] = r = dict(U=round(float(u.mean()), 2), ci95=np.quantile(w @ u, [.025, .975]).round(2).tolist(), changed=int(s[6]), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])], CHAIR_i=round(float(100 * s[2] / s[1]), 2), CIDEr=round(float(m[:, 0].mean()), 4), words=round(float(np.mean([len(cap[i].split()) for i in order])), 2)); print(f"  {k:8s}", r)
        stuck = [i for i in cut if arms["primary"][i] == drafts[i]]; rest = [i for i in cut if arms["primary"][i] != drafts[i]]
        for tag, S in (("stuck", stuck), ("solved", rest)):
            print(f"  {tag}: {len(S)} doubted ({sum(not cut[i]['right'] for i in S)} wrong words); summed U:", {k: round(sum(per[src, k][i][0] for i in S) / 100, 1) for k in arms}) if fit else None
        if src == "beam":
            texts = {}
        law_texts |= {f"{src}|{i}|{cut[i]['cls']}": dict(retell="" if arms["consistent"][i] == drafts[i] else arms["consistent"][i]) for i in cut}
        texts |= {f"{src}|{i}": dict(draft=drafts[i], primary=arms["primary"][i], retold=arms["A+B"][i], cascade=arms["cascade"][i], consistent=arms["consistent"][i], right=bool(cut[i]["right"]), word=cut[i].get("obj"), beliefs=beliefs(claims.get(i, []))) for i in cut}
    for k in ("cascade", "A+B", "consistent", "likely", "B"):
        d = {}
        for src in [s for s in ("beam", "n1", "n2", "git") if (s, k) in per]:
            for i in per[src, k]:
                d.setdefault(i, []).append(np.subtract(per[src, k][i], per[src, "primary"][i]))
        v = np.array([np.mean(x, 0) for x in d.values()]); n = len(v); w = np.random.default_rng(415).multinomial(n, np.full(n, 1 / n), 4000) / n; out[f"{k} - primary"] = {q: [round(float(v[:, j].mean()), 2), *np.quantile(w @ v[:, j], [.025, .975]).round(2).tolist()] for j, q in enumerate(("U", "removal"))}; print(k, "- primary, all drafts:", out[f"{k} - primary"])
    if by == "gate":
        cache.save_json(law_texts, Q.law.OUT / f"retell_law_{split}.json")
    if not fit and (HERE / f"retell_again_dev_{by}.json").exists():
        assert cache.load_json(HERE / f"retell_again_dev_{by}.json") == out, "dev was already read, and this is another result"
    cache.save_json(out, HERE / f"retell_again_{split}_{by}.json"); cache.save_json(texts, HERE / f"retell_again_{split}_{by}_texts.json")


def named(text, cls, metric):
    """The COCO object behind the doubted word; the rule cannot avoid a word it has no name for."""
    from human_gate import coco_object
    o = coco_object(text, dict(cls=cls), metric); assert o, (text, cls); return o


def lo(p):
    p = min(max(float(p), 1e-6), 1 - 1e-6); return float(np.log(p / (1 - p)))


G_ = Q.G


def primary(split, src, T, p, drafts):
    """Today's system with today's gate."""
    law = Q.law; X = cache.load_json(N.OUT / "named_texts.json"); W = cache.load_json(law.OUT / f"law_{split}.json")
    if src == "beam" or src == "git":
        s = dict(fit="fit", dev=dict(beam="dev", git="git")[src] if src in ("beam", "git") else "")[split]; cut = {}
        for n in L.names(s):
            for f, get in ((HERE.parent / "zoom" / "out" / f"zoom_{n}.json", lambda v: v["text"]), (law.OUT / f"zoomed_{n}.json", lambda v: v)):
                for i, q in (cache.load_json(f) if f.exists() else {}).items():
                    for c, v in q.items():
                        cut.setdefault((i, c), get(v).get("cut"))
        texts = lambda i, c: dict(re_look=X[f"{s}|{i}|{c}"]["re_look"], cut=cut.get((i, c)))
    else:
        texts = lambda i, c: W[f"{src}|{i}|{c}"]
    return drafts | {i: C.words(C.cascade(drafts[i], T[j]["cls"], texts(i, T[j]["cls"]), L.STEPS["untrained"])) for i, j in C.worst(T, p).items()}


if __name__ == "__main__":
    coco.register(); main(*sys.argv[1:])
