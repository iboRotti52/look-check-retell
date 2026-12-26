"""The final gate: P(word is right) from human labels on beam and harder drafts of the cocofit images (protocol, "Final kapının tarifi"). CPU.

    python explore/combined/final_gate.py          # -> explore/combined/{gate.json,oof.json}
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; E = HERE.parent
sys.path[:0] = [str(E / "second_look"), str(E / "evidence"), str(HERE.parents[1]), str(HERE.parents[1] / "scripts")]
import analyse as second  # noqa: E402
from lcr import cache, chair, coco, config, trust  # noqa: E402
from lcr.vocab import CLASSES  # noqa: E402

P, SOURCES = config.CACHE / "pipeline", ("", "-n1", "-n2")
BASE = ["margin", "share"]
MODELS = {"belief": BASE, "+look": [*BASE, "look"], "+vqa": [*BASE, "vqa"], "+look+vqa": [*BASE, "look", "vqa"],
          "+lp": [*BASE, "lp"], "+lp+vqa": [*BASE, "lp", "vqa"]}


def load(shards=(0, 1, 2)):
    coco.register(); metric, T = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), []
    for s, src in enumerate(SOURCES):
        for k in shards:
            f = P / f"A_cocofit{k}{src}_lcr4"
            if not Path(f"{f}_second.npz").exists():
                continue
            vqa, big = cache.load_json(Path(f"{f}_vqaword.json")), Path(f"{f}_large.npz")
            for t in second.table(cache.load_json(Path(f"{f}.json")), cache.load_json(Path(f"{f}_capsig.json")),
                                  {i: v["sample"] for i, v in cache.load_json(Path(f"{f}_cons.json")).items()}, coco.row, metric,
                                  dict(np.load(f"{f}_second.npz")), dict(np.load(big)) if big.exists() else None, CLASSES):
                T.append(dict(t, src=s, vqa=vqa.get(t["id"], {}).get(t["cls"], np.nan)))
    return T


def fit(X, y, src, sources, steps=60, l2=1.0):
    """Ridge logistic with shared slopes and one intercept per source. -> (mu, sd, slopes, intercept of the beam drafts)."""
    keep = np.isin(src, sources); X, y, src = X[keep], y[keep].astype(float), src[keep]
    mu, sd = X.mean(0), X.std(0) + 1e-9
    D = np.c_[(X - mu) / sd, np.stack([src == s for s in sources], 1).astype(float)]
    w, R = np.zeros(D.shape[1]), np.diag([l2] * X.shape[1] + [1e-6] * len(sources))
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(D @ w))); g = D.T @ (p - y) + R @ w
        w -= np.linalg.solve((D * (p * (1 - p))[:, None]).T @ D + R, g)
    return dict(mu=mu.tolist(), sd=sd.tolist(), w=[float(w[X.shape[1]]), *w[:X.shape[1]].tolist()])      # sources[0] is beam: lcr.trust layout


def predict(m, X):
    return 1 / (1 + np.exp(-(m["w"][0] + (X - m["mu"]) / m["sd"] @ np.array(m["w"][1:]))))


def main():
    T = load(); F = {k: np.array([t[k] for t in T]) for k in T[0]}
    ids, img = np.unique(F["id"], return_inverse=True); fold = np.random.default_rng(415).integers(0, 5, len(ids))[img]
    y, src = F["right"].astype(bool), F["src"]; have = [s for s in range(3) if (src == s).any()]
    n_images = 1000 * len({t["id"].split("_")[0] for t in T})
    print({SOURCES[s] or "beam": (int((src == s).sum()), int((~y & (src == s)).sum())) for s in have}, "(claims, wrong)")
    pooled = second.analyse([{k: v for k, v in t.items() if k != "src"} for t in T], n_boot=500)
    print("second look, all drafts:", pooled["decision"], json.dumps(pooled["all"]["difference"]))
    look = pooled["decision"].startswith("second look"); rep = dict(second_look=pooled, look_allowed=look, models={})
    W = np.random.default_rng(415).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 1000)
    beam, P_ = src == 0, {}
    for name, feats in MODELS.items():
        if "look" in feats and not look:
            continue
        X = np.c_[tuple(F[f] for f in feats)].astype(float)
        if not np.isfinite(X).all():
            print(name, "skipped: missing values", int((~np.isfinite(X).all(1)).sum())); continue
        for tag, S in (("beam", [0]), ("pooled", have)):
            p = np.full(len(y), np.nan)
            for g in range(5):
                p[fold == g] = predict(fit(X[fold != g], y[fold != g], src[fold != g], S), X[fold == g])
            f = beam & (p < .5); per = np.bincount(img, np.where(f, np.where(y, -1., 1.), 0.), len(ids)); b = 100 * (W @ per) / n_images
            P_[name, tag] = p
            rep["models"][f"{name}/{tag}"] = dict(U=float(100 * per.sum() / n_images), se=float(b.std()), ci95=[float(v) for v in np.quantile(b, [.025, .975])],
                                                  wrong=int((f & ~y).sum()), right=int((f & y).sum()), auroc=second.auc(p[beam], y[beam], np.ones(beam.sum())), features=feats)
            r = rep["models"][f"{name}/{tag}"]; print(f"{name:10s} {tag:6s} U {r['U']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] flags {r['wrong']}w/{r['right']}r AUROC {r['auroc']:.3f}")
    M = rep["models"]; best_of = {n: ("pooled" if M[f"{n}/pooled"]["U"] >= M[f"{n}/beam"]["U"] else "beam") for n in MODELS if f"{n}/beam" in M}
    U = {n: M[f"{n}/{t}"] for n, t in best_of.items()}; top = max(U, key=lambda n: U[n]["U"])
    pick = min((n for n in U if U[n]["U"] >= U[top]["U"] - U[top]["se"]), key=lambda n: (len(MODELS[n]), -U[n]["U"])); tag = best_of[pick]
    X = np.c_[tuple(F[f] for f in MODELS[pick])].astype(float)
    gate = dict(fit(X, y, src, have if tag == "pooled" else [0]), features=MODELS[pick], name=pick, data=tag, fitted_on="cocofit, human object labels")
    print("gate:", pick, tag, gate["w"])
    cache.save_json(dict(gate, report=rep), HERE / "gate.json")
    cache.save_json([dict(id=T[j]["id"], cls=T[j]["cls"], p=float(P_[pick, tag][j]), right=bool(y[j])) for j in np.flatnonzero(beam)], HERE / "oof.json")


if __name__ == "__main__":
    main()
