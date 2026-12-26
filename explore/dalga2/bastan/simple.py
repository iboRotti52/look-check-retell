"""Q2: one doubt, one repair. A draft in which a non-word, an object or an action is not believed gives way to the captioner's own caption that people would most likely say among those in which everything is believed. CPU.
    python simple.py            # cocodev, beam and GIT -> simple.json, tmp/texts.json (B0 / LCR / one on every caption where the last two differ)"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/genel/ilk_ilkeler"), str(ROOT / "explore/learned"), str(ROOT / "explore/combined")]
import say as S
import eye_law
import spelling
from lcr import cache, chair, coco, config
Y, C, W, VS = S.Y, S.Y.C, S.W, S.VS
def pools():
    out = cache.load_json(HERE / "tmp/pools.json")
    for s in ("cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git"):      # the published draws replace mine
        for i, v in cache.load_json(Y.OUT / f"sys_{s}.json")["doubted"].items(): out[i] = v["pool"]
    return out
def kinds(stem):
    """{image: why the draft is doubted}: the doubts of the present system, nothing added"""
    D, V = cache.load_json(Y.OUT / f"sys_{stem}.json"), cache.load_json(Y.OUT / f"verb_{stem}.json"); k = {}
    for n, q in (("word", D["spelt"]), ("object", D["doubted"]), ("action", V)):
        for i in q: k.setdefault(i, []).append(n)
    return k
def one(stem, weight, metric, B, real, pool, no_eye=False, word_eye=False, look=None, undoubted=False):
    """word_eye: objects too are asked of the word eye, taught by human captions only; an object it has no name for is not asked"""
    images = stem.split("-")[0]; raw = {r["id"]: r["draft"] for r in cache.load_json(Y.P / f"A_{stem}_lcr4.json")}; eye = VS.Eye(images); z = np.load(config.CACHE / "learned" / f"tag_{images}.npz"); nm = list(map(str, z["names"])); seen = {str(i): dict(zip(nm, map(float, v))) for i, v in zip(z["ids"], z["logits"])}
    said = lambda t: set(metric.mentions(t)) - {"orange"}; new, none = dict(raw), []; K = kinds(stem); believed = lambda i, o: B(seen[i][o]) >= .5
    if word_eye:
        import one_eye as O
        t0, E1 = cache.load_json(HERE / "one_eye.json")["belief"], O.One(images); believed = lambda i, o: o not in E1.names or t0[0] * O.lg(E1.share(i, o)) + t0[1] >= 0; K = {**{i: k for i, k in K.items() if k != ["object"]}, **cache.load_json(HERE / "tmp/one_doubts.json")[stem]}
    if undoubted: K = [i for i in pool if i in raw and i not in K]
    edits = {i: {v["edits"][look]: v["lp"][v["edits"][look]]} for i, v in cache.load_json(Y.OUT / f"sys_{stem}.json")["doubted"].items() if v["edits"][look]} if look else {}
    for i in K:
        if i not in pool: none.append(i); continue
        home, use = C.words(raw[i]), {n: float(eye.p[i][k]) for n, k in eye.at.items() if n[0] != "?"}
        ok = lambda t: t and t != home and not C.broken(t, home) and spelling.broken(t, real) is None and len(t.split()) >= S.SHORT and all(believed(i, o) for o in said(t)) and all((p := eye.true(i, a["lemma"])) is None or p >= VS.LOW for a in W.actions(t))
        t = S.choose(pool[i] | edits.get(i, {}), ok, None if no_eye else use, weight)
        if t: new[i] = t
        else: none.append(i)
    return {i: S.R.once(t) for i, t in new.items()}, none
def rows(stem):
    """Drop-in for lcr_rows.rows, after pools.py stems: its rows plus one_look (the candidate for the system), one (without Look's rewrite) and one_elsewhere (another place instead of Look's)."""
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); pool = {i: v["pool"] for i, v in cache.load_json(Y.OUT / f"sys_{stem}.json")["doubted"].items()} | cache.load_json(Y.OUT / f"own_{stem}.json"); a = cache.load_json(S.HERE / "say_idf.json"), metric, Y.E.belief(), spelling.lexicon(), pool
    return S.R.rows(stem) | {n: one(stem, *a, look=k)[0] for n, k in (("one_look", "re_look"), ("one", None), ("one_elsewhere", "re_else"))}
def main():
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); B, real, pool, weight = Y.E.belief(), spelling.lexicon(), pools(), cache.load_json(S.HERE / "say_idf.json"); ev = eye_law.ev(); out, T = {}, {}; more = dict(pool)
    for s in ("cocodev0-n1", "cocodev1-n1", "cocodev0-n2", "cocodev1-n2"):      # images doubted in a sampled draft: stored pools for the control
        for i, v in cache.load_json(Y.OUT / f"sys_{s}.json")["doubted"].items(): more.setdefault(i, v["pool"])
    for name, stems in dict(beam=("cocodev0", "cocodev1"), GIT=("cocodev0-git", "cocodev1-git")).items():
        G, raw, K, none = {a: {} for a in ("words", "LCR", "say", "one", "one_no_eye", "one_eye", "one_look", "undoubted")}, {}, {}, []
        for s in stems:
            q = S.rows(s, weight); raw |= {r["id"]: r["draft"] for r in cache.load_json(Y.P / f"A_{s}_lcr4.json")}; K |= kinds(s); G["words"] |= q["words"]; G["LCR"] |= q["system"]; G["say"] |= {i: S.R.once(t) for i, t in q["say"].items()}; n, x = one(s, weight, metric, B, real, pool); G["one"] |= n; none += x; G["one_eye"] |= one(s, weight, metric, B, real, pool, word_eye=True)[0]; G["one_look"] |= one(s, weight, metric, B, real, pool, look="re_look")[0]; G["undoubted"] |= one(s, weight, metric, B, real, more, undoubted=True)[0]; G["one_no_eye"] |= one(s, weight, metric, B, real, pool, True)[0]
        ids = sorted(raw); man = {i: coco.row(i) for i in ids}; m = {a: ev(c, raw, man, metric) for a, c in dict(B0=raw, **G).items()}; u = {a: C.utility(x) for a, x in m.items()}; b = np.random.default_rng(415).integers(0, len(ids), (3000, len(ids))); ci = lambda d, r=2: [round(float(d.mean()), r), *np.quantile(d[b].mean(1), [.025, .975]).round(r).tolist()]
        out[name] = dict(doubted={k: sum(k in v for v in K.values()) for k in ("word", "object", "action")}, no_repair=len(none), rows={a: dict(U=ci(u[a]), minus_words=ci(u[a] - u["words"]), minus_LCR=ci(u[a] - u["LCR"]), CHAIR_i=round(float(100 * x[:, 2].sum() / x[:, 1].sum()), 2), recall=round(float(100 * x[:, 5].sum() / x[:, 4].sum()), 2), CIDEr=round(float(x[:, 0].mean()), 4), CIDEr_minus_LCR=ci(x[:, 0] - m["LCR"][:, 0], 4), changed=int(x[:, 6].sum()), removed=[int(x[:, 7].sum()), int(x[:, 8].sum())], added=[int(x[:, 9].sum()), int(x[:, 10].sum())]) for a, x in m.items()})
        for a, r in out[name]["rows"].items(): print(name, a, r)
        at = {i: n for n, i in enumerate(ids)}
        for k in ("word", "object", "action"):
            j = [at[i] for i in K if k in K[i]]
            if j: out[name][f"by_{k}"] = {a: dict(U=round(100 * float(u[a][j].mean()) / 100, 1), CIDEr=round(float(m[a][j, 0].mean()), 3), words=round(float(np.mean([len(C.words(({**dict(B0=raw), **G})[a][ids[n]]).split()) for n in j])), 1)) for a in m}; print(name, k, len(j), out[name][f"by_{k}"])
        j = [at[i] for i in ids if i in more and i not in K]; out[name]["undoubted"] = dict(images=len(j), changed=int(m["undoubted"][j, 6].sum()), U_per_100=round(float(u["undoubted"][j].mean()), 1), removed=m["undoubted"][j][:, 7:9].sum(0).astype(int).tolist(), added=m["undoubted"][j][:, 9:11].sum(0).astype(int).tolist(), CIDEr=[round(float(m[a][j, 0].mean()), 3) for a in ("B0", "undoubted")]); print(name, "same repair, nobody doubted", out[name]["undoubted"], "| no repair found:", len(none))
        for i in ids:
            if C.words(G["one_look"][i]) != C.words(G["LCR"][i]) and i in K: T[f"{name}:{K[i][0]}|{i}"] = dict(B0=C.words(raw[i]), LCR=C.words(G["LCR"][i]), one=C.words(G["one"][i]), one_look=C.words(G["one_look"][i]))
    cache.save_json(out, HERE / "simple.json"); cache.save_json(T, HERE / "tmp/texts.json"); by = {}
    for k in sorted(T): by.setdefault(k.split("|")[0].split(":")[1], []).append(k)
    rng = np.random.default_rng(415); pick = [q[j] for q in by.values() for j in sorted(rng.permutation(len(q))[:40])]; cache.save_json({k: T[k] for k in pick}, HERE / "tmp/sheet_texts.json"); cache.save_json({k: len(q) for k, q in by.items()}, HERE / "tmp/counts.json"); print(len(T), "captions differ", {k: len(q) for k, q in by.items()}, "printed", len(pick))
if __name__ == "__main__": main()
