"""How obedient should Retell be? CEM+ above w*, the untrained rewrite below (protocol, "Dereceli itaat"). CPU -> graded.json"""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import compare as C  # noqa: E402
import ladder as L  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402


def threshold(gain, wrong):
    """gain: {"untrained", "CEM+"} -> U of editing each claim. w* above which obeying pays."""
    da = (gain["CEM+"] - gain["untrained"])[wrong].mean(); db = -(gain["CEM+"] - gain["untrained"])[~wrong].mean()
    return float(np.clip(db / (da + db), 0, 1)) if da + db > 0 else 1.0, float(da), float(db)


def load(split, ev, metric, raw=False):
    T, p = L.claims_and_p(split); drafts, texts = {}, {}
    for n in L.names(split):
        drafts.update({r["id"]: r["draft"] for r in cache.load_json(L.G.P / f"A_{n}_lcr4.json")})
        for f, get in ((C.E / "zoom" / "out" / f"zoom_{n}.json", lambda v: v["text"]), (HERE / "out" / f"zoomed_{n}.json", lambda v: v), (HERE / "out" / f"matched_{n}.json", lambda v: v)):
            for i, q in (cache.load_json(f) if f.exists() else {}).items():
                for c, v in q.items():
                    texts.setdefault((i, c), {}).update(get(v))
    if raw:
        return T, p, list(drafts), texts, drafts
    man = {i: coco.row(i) for i in drafts}

    def score(edits):                                                   # {image: (class, executor)} -> per-image metric rows
        cap = dict(drafts); cap.update({i: C.cascade(drafts[i], c, texts[i, c], L.STEPS[e]) for i, (c, e) in edits.items()})
        return ev["score_captions"](cap, drafts, man, metric)
    return T, p, list(drafts), score


def main():
    coco.register(); ev = runpy.run_path(str(config.ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair"); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt")
    T, p, ids, score = load("fit", ev, metric); at = {i: n for n, i in enumerate(ids)}; y = np.array([t["right"] for t in T]); use = np.flatnonzero(~y | (p < .5)); gain = {}
    for e in ("untrained", "CEM+"):
        gain[e] = per_claim(T, use, e, score, at)
    w, da, db = threshold(gain, ~y[use]); R = dict(w_star=w, da=da, db=db, n_wrong=int((~y).sum()), n_false_alarm=int((y & (p < .5)).sum()), sets={}); print("w*", round(w, 3), "da", round(da, 3), "db", round(db, 3), R["n_wrong"], R["n_false_alarm"])
    pool = {}
    for split in ("fit", "dev", "git"):
        if split != "fit":
            T, p, ids, score = load(split, ev, metric); y = np.array([t["right"] for t in T])
        todo = C.worst(T, p); at = {i: n for n, i in enumerate(ids)}; hit = [at[i] for i, j in todo.items() if not y[j]]; R["sets"][split] = dict(obeyed=int(sum(1 - p[j] > w for j in todo.values())), doubted=len(todo)); N = len(ids)
        W = np.random.default_rng(415).multinomial(N, np.full(N, 1 / N), 2000) / N
        for name in ("untrained", "CEM+", "graded"):
            m = score({i: (T[j]["cls"], name if name != "graded" else "CEM+" if 1 - p[j] > w else "untrained") for i, j in todo.items()}); u = C.utility(m); s = m.sum(0)
            R["sets"][split][name] = dict(U=float(u.mean()), ci95=np.quantile(W @ u, [.025, .975]).round(2).tolist(), repaired=int(((m[hit, 7] > 0) & (m[hit, 9] == 0)).sum()), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])], CHAIR_i=float(100 * s[2] / s[1]))
            if split != "fit":
                q = pool.setdefault(name, [0., 0]); q[0] += u.mean() / 2; q[1] += R["sets"][split][name]["repaired"]
            print(split, name, R["sets"][split][name])
    R["pooled"] = {n: dict(U=float(a), repaired=int(b)) for n, (a, b) in pool.items()}; g, n = R["pooled"]["graded"], R["pooled"]["untrained"]
    R["adopted"] = g["U"] >= n["U"] - 1e-9 and g["repaired"] > n["repaired"]; print("pooled", R["pooled"], "adopted:", R["adopted"]); cache.save_json(R, HERE / "graded.json")


def per_claim(T, use, e, score, at):
    """U of editing each claim alone. Claims of one image go to different passes, so each pass edits every image once."""
    out, left = np.zeros(len(use)), list(range(len(use)))
    while left:
        now = {}
        for k in left:
            now.setdefault(T[use[k]]["id"], k)
        u = C.utility(score({i: (T[use[k]]["cls"], e) for i, k in now.items()})) / 100
        for i, k in now.items():
            out[k] = u[at[i]]
        left = [k for k in left if k not in now.values()]
    return out


if __name__ == "__main__":
    main()
