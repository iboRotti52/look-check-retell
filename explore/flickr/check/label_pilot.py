"""Which labels teach a Check most? Linear probes on the frozen BLIP features of the cache; only the labels differ (NOT.md, "Pilot"). CPU.

    python explore/flickr/check/label_pilot.py features       # pooled features -> tmp/feat_{train,validation}.npy
    python explore/flickr/check/label_pilot.py fit            # -> out/pilot.json
"""
import sys

import numpy as np

import count_things as K
import thing_reader as X
import nouns as N
from lcr import cache, config, data

TMP = N.HERE / "tmp"


def features():
    TMP.mkdir(exist_ok=True)
    for s in ("train", "validation"):
        z = np.load(config.CACHE / f"blip/{s}.f16.npy", mmap_mode="r"); out = []
        for b in range(0, len(z), 100):
            x = np.asarray(z[b:b + 100], np.float32); g = x[:, 1:]; out.append(np.concatenate([x[:, 0], g.mean(1), g.max(1)], 1))
        np.save(TMP / f"feat_{s}.npy", np.concatenate(out)); print(s, len(z))


def cells(ids, drafts):
    """kind (0 silent, 1 near, 2 rival, 3 said), share and "our draft names it", image x thing"""
    kind, share, own = np.zeros((len(ids), len(N.NAMES)), int), np.zeros((len(ids), len(N.NAMES)), np.float32), np.zeros((len(ids), len(N.NAMES)), bool); code = dict(silent=0, near=1, rival=2, said=3)
    for r, i in enumerate(ids):
        c = tuple(data.references(i))
        for k, n in enumerate(N.NAMES):
            a, s = N.answer(n, c); kind[r, k], share[r, k] = code[a], s
        own[r, [N.NAMES.index(n) for n in N.claims(drafts.get(i, ""))]] = True
    return kind, share, own


def schemes(kind, share, own, ids):
    Y = (kind == 3).astype(np.float32); one = np.ones_like(Y); K_ = K.chao([tuple(data.references(i)) for i in ids]); there = np.array([K_[n][1] for n in N.NAMES]) / np.maximum((kind == 0).sum(0), 1)
    b = np.where(kind == 1, 0, one); return {"a": (Y, one), "b": (Y, b), "c": (Y, np.where(kind == 0, .1, b)), "d": (np.where(kind == 0, np.minimum(there, .5), Y), b), "e": (Y, np.where(own & (kind == 0), 0, np.where(own & (kind == 2), 5 * b, b))),
            "a-": (Y, np.where(kind == 3, one, .1)), "c3": (Y, np.where(kind == 0, .3, b)), "c03": (Y, np.where(kind == 0, .03, b)), "r": (Y, np.where(kind == 0, .1, np.where(kind == 2, 3 * b, b)))}


def fit(X_, Y, M, l2, steps=60):
    import torch
    X_, Y, M = (torch.tensor(np.asarray(a), dtype=torch.float32) for a in (X_, Y, M)); base = ((Y * M).sum(0) + .5) / (M.sum(0) + 1); w = torch.zeros(X_.shape[1], Y.shape[1], requires_grad=True); b = torch.logit(base).clone().requires_grad_(True); o = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def f():
        o.zero_grad(); l = (torch.nn.functional.binary_cross_entropy_with_logits(X_ @ w + b, Y, reduction="none") * M).sum(0).div(M.sum(0)).sum() + l2 * w.square().sum(); l.backward(); return l
    o.step(f); return w.detach().numpy(), b.detach().numpy()


def auc(s, bad):
    """P(a wrong claim scores below a right one)"""
    return float((s[bad][:, None] < s[~bad][None]).mean() + .5 * (s[bad][:, None] == s[~bad][None]).mean())


def main():
    feat = {s: np.load(TMP / f"feat_{s}.npy") for s in ("train", "validation")}; at = lambda i: feat[i.split("_")[0]][int(i.split("_")[1])]; B = {r["id"]: r["draft"] for r in cache.load_json(K.FILES["B"])}; out = set(X.held()); ids = [i for h in "AB" for i in data.ids(h) if i not in out]; F = np.array([at(i) for i in ids]); mu, sd = F.mean(0), F.std(0) + 1e-3; scale = lambda f: (f - mu) / sd / f.shape[-1] ** .5; F = scale(F); S = schemes(*cells(ids, B), ids)
    E = [(i, c) for i, c in X.items() if c["truth"] != "unclear"]; col = {n: k for k, n in enumerate(N.NAMES)}; Q = {"exam, all": ([(i, c["thing"]) for i, c in E], np.array([c["truth"] == "no" for _, c in E]))}; un = [k for k, (_, c) in enumerate(E) if c["answer"] != "said"]; Q["exam, unsaid"] = ([Q["exam, all"][0][k] for k in un], Q["exam, all"][1][un])
    for s in ("validation", "validation-git"):
        q = [(c[0], c[1], c[2] == "rival") for c in K.claims_of(s) if c[2] == "rival" and c[3] > .5 or c[2] == "said" and c[3] > .3]; Q[f"{s}, rival against said (proxy)"] = ([x[:2] for x in q], np.array([x[2] for x in q]))
    R, P = {}, {}; A = [*S, 'a0', 'c0']
    for l2 in (.001, .003, .01):
        for a, (Y, M) in S.items():
            w, b = fit(F, Y, M, l2); base = np.log(((Y * M).sum(0) + .5) / (((1 - Y) * M).sum(0) + .5))
            for q, (c, bad) in Q.items():
                P[a, l2, q] = np.array([scale(at(i)) @ w[:, col[n]] + b[col[n]] for i, n in c])
                if a in "ac":
                    P[a + "0", l2, q] = P[a, l2, q] - np.array([base[col[n]] for _, n in c])
            print(a, l2, {q: round(auc(P[a, l2, q], bad), 3) for q, (_, bad) in Q.items()}, flush=True)
    for q, (c, bad) in Q.items():
        g = np.unique([i for i, _ in c], return_inverse=True)[1]; where = [np.flatnonzero(g == k) for k in range(g.max() + 1)]; r = np.random.default_rng(415); D = [np.concatenate([where[k] for k in r.integers(0, len(where), len(where))]) for _ in range(400)]; mean = lambda a, k: np.mean([auc(P[a, l, q][k], bad[k]) for l in (.001, .003, .01)]); R[q] = dict(claims=len(bad), wrong=int(bad.sum()), auroc={a: round(float(mean(a, np.arange(len(bad)))), 3) for a in A}, minus_a={a: [round(float(mean(a, np.arange(len(bad))) - mean("a", np.arange(len(bad)))), 3), *np.quantile([mean(a, k) - mean("a", k) for k in D if bad[k].any()], [.025, .975]).round(3).tolist()] for a in A if a != "a"}, c_minus={a: [round(float(mean('c', np.arange(len(bad))) - mean(a, np.arange(len(bad)))), 3), *np.quantile([mean('c', k) - mean(a, k) for k in D if bad[k].any()], [.025, .975]).round(3).tolist()] for a in ('a-', 'a0', 'c0')}); print(q, R[q])
    cache.save_json(R, N.HERE / "out/pilot.json")


if __name__ == "__main__":
    dict(features=features, fit=main)[sys.argv[1]]()
