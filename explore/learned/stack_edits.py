"""Real edits of the claims that only the stacked gate doubts (protocol, "yeniden açma").

    python explore/learned/stack_edits.py jobs        # CPU -> explore/combined/out/stack_jobs.json
    python explore/learned/stack_edits.py write       # GPU -> explore/combined/out/stack_edits.json
    python explore/learned/stack_edits.py merge       # after adoption: the new edits join the files of law.py
    python explore/learned/stack_edits.py score       # CPU -> stack_edits_result.json and the texts for the blind judge
"""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(HERE.parent / "evidence"), str(ROOT), str(ROOT / "scripts")]
import threshold_write as W  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

law, R, C, OUT = W.law, W.R, W.law.C, W.R.OUT
SOURCES = dict(fit=("beam", "n1", "n2"), dev=("beam", "git", "n1", "n2"))


def gates(split, src, metric, S):
    """Claims, P of today's gate and of the stacked gate (beam cocofit: both out of the same folds), rows."""
    G, N = law.G, law.N; gate, full = cache.load_json(ROOT / "explore/combined/gate_clean.json"), cache.load_json(HERE / "stack.json")["gate"]
    T, p, rows = (N.gated("fit", metric) if src == "beam" else law.doubts_fit(src, metric)) if split == "fit" else law.doubts(src, metric, gate); has = np.array([(t["id"], src, t["cls"]) in S for t in T]); A = np.array([[t[f] for f in G.BASE] for t in T], float); s = np.array([S[t["id"], src, t["cls"]]["all"] if h else 0. for t, h in zip(T, has)]); X = np.c_[A, s]
    if split == "fit" and src == "beam":
        y = np.array([t["right"] for t in T]); ids, g = np.unique([t["id"] for t in T], return_inverse=True); q = np.zeros(len(y)); fold = np.random.default_rng(415).integers(0, 5, len(ids))[g]
        for k in range(5):
            m = fold != k; q[~m] = G.predict(G.fit(X[m & has], y[m & has], np.zeros((m & has).sum(), int), [0]), X[~m])
    else:
        q = G.predict(full, X)
    return T, np.asarray(p, float), np.where(has, q, p), rows


def jobs():
    import learned_decide as D
    from human_gate import coco_object
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); out = []
    for split, sources in SOURCES.items():
        S = D.scores("cocofit" if split == "fit" else "cocodev", 3 if split == "fit" else 2); own, share = {}, {}
        for s in law.shards(split):
            own |= {r["id"]: r["draft"] for r in cache.load_json(R.P / f"A_{s}_lcr4.json")}; f = R.P / f"A_{s}_lcr4_cons100.json"
            share |= {i: {c: sum(map(int, h[:50])) / 50 for c, h in v["hits"].items()} for i, v in cache.load_json(f).items()} if f.exists() else {i: v["sample"] for i, v in cache.load_json(law.N.DRAWS50 / f"A_{s}_lcr4_cons.json").items()}
        for src in sources:
            T, p, q, rows = gates(split, src, metric, S); a, b = C.worst(T, p), C.worst(T, q); new = {i: j for i, j in b.items() if a.get(i) != j}
            print(split, src, "doubted today", len(a), "stacked", len(b), "new claims", len(new), "dropped images", len(set(a) - set(b)))
            out += [dict(key=f"{split}|{src}|{i}|{T[j]['cls']}", id=i, row=dict(rows[i], claims=[x for x in rows[i]["claims"] if x["cls"] == T[j]["cls"]][:1]), cls=T[j]["cls"], word=coco_object(rows[i]["draft"], dict(cls=T[j]["cls"]), metric), own=own[i], share=share[i]) for i, j in new.items()]
    have = cache.load_json(OUT / "stack_edits.json") if (OUT / "stack_edits.json").exists() else {}; out = [q for q in out if q["key"] not in have]; print(len(have), "edits exist,", len(out), "are missing:", [q["key"] for q in out])
    cache.save_json(out, OUT / "stack_jobs.json")


def write():
    coco.register(); J = cache.load_json(OUT / "stack_jobs.json"); dst = OUT / "stack_edits.json"; cache.save_json((cache.load_json(dst) if dst.exists() else {}) | {q["key"]: e for q, e in zip(J, W.edits(J, cache.load_json(ROOT / "explore/combined/gate_clean.json"), "stack"))}, dst)


def merge():
    """Adds the edits of the newly doubted claims to law_<split>.json and retell_law_<split>.json; existing entries are kept."""
    E = cache.load_json(OUT / "stack_edits.json")
    for split in SOURCES:
        a, b = cache.load_json(OUT / f"law_{split}.json"), cache.load_json(OUT / f"retell_law_{split}.json")
        for key, e in E.items():
            s, rest = key.split("|", 1)
            if s == split:
                a.setdefault(rest, dict(re_look=e["re_look"], cut=e["cut"])); b.setdefault(rest, dict(retell=e["retell"]))
        cache.save_json(a, OUT / f"law_{split}.json"); cache.save_json(b, OUT / f"retell_law_{split}.json"); print(split, len(a), len(b))


def score():
    import learned_decide as D
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair"); new = cache.load_json(OUT / "stack_edits.json"); res, diff, texts = {}, {}, {}
    for split, sources in SOURCES.items():
        S = D.scores("cocofit" if split == "fit" else "cocodev", 3 if split == "fit" else 2); told = law.told(split); stored = cache.load_json(OUT / f"law_{split}.json"); X = cache.load_json(law.N.OUT / "named_texts.json")
        for src in sources:
            T, p, q, rows = gates(split, src, metric, S); drafts = {i: C.words(r["draft"]) for i, r in rows.items()}; cap = {}
            get = law.texts_beam_git(src) if split == "dev" and src in ("beam", "git") else (lambda i, c: stored[f"{src}|{i}|{c}"]) if src != "beam" else beam_fit(X)
            for name, prob in (("today", p), ("stack", q)):
                cap[name] = drafts | {i: C.words(C.cascade(drafts[i], T[j]["cls"], new.get(f"{split}|{src}|{i}|{T[j]['cls']}") or dict(get(i, T[j]["cls"]), retell=told[f"{src}|{i}|{T[j]['cls']}"]), law.STEPS)) for i, j in C.worst(T, prob).items()}
            man = {i: coco.row(i) for i in drafts}; M = {n: ev["score_captions"](c, drafts, man, metric) for n, c in cap.items()}; u = {n: C.utility(m) for n, m in M.items()}
            for n, m in M.items():
                s = m.sum(0); res[f"{split}|{src}|{n}"] = dict(U=float(u[n].mean()), doubted=len(C.worst(T, p if n == "today" else q)), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])], CHAIR_i=float(100 * s[2] / s[1]), CIDEr=float(m[:, 0].mean())); print(split, src, n, {k: round(v, 3) if isinstance(v, float) else v for k, v in res[f"{split}|{src}|{n}"].items()})
            for i, d in zip(drafts, u["stack"] - u["today"]):
                diff.setdefault((split, i), []).append(d)
            texts |= {f"{src}|{i}": dict(draft=drafts[i], today=cap["today"][i], stack=cap["stack"][i]) for i in drafts if split == "dev" and cap["today"][i] != cap["stack"][i]}
    ci = lambda v: [round(float(v.mean()), 3), *np.quantile(v[np.random.default_rng(415).integers(0, len(v), (4000, len(v)))].mean(1), [.025, .975]).round(3).tolist()]; val = lambda s: np.array([np.mean(v) for (p, _), v in diff.items() if p in s])
    res["difference"] = {k: ci(val(s)) for k, s in dict(fit=("fit",), dev=("dev",), both=("fit", "dev")).items()}; res["numbers pass"] = res["difference"]["dev"][0] > 0 and res["difference"]["both"][1] > 0; print("stack - today, real U", res["difference"], "passes:", res["numbers pass"], "| dev captions that differ", len(texts)); cache.save_json(res, HERE / "stack_edits_result.json"); cache.save_json(texts, HERE / "stack_dev_texts.json")


def beam_fit(X):
    cut = {(i, c): v["text"].get("cut") for n in law.L.names("fit") for i, q in cache.load_json(HERE.parent / "zoom/out" / f"zoom_{n}.json").items() for c, v in q.items()}; return lambda i, c: dict(re_look=X[f"fit|{i}|{c}"]["re_look"], cut=cut.get((i, c)))


if __name__ == "__main__":
    dict(jobs=jobs, write=write, score=score, merge=merge)[sys.argv[1]]()
