"""When does correction pay? One frozen system on drafts of four error rates, predicted before it is measured (protocol, "Kural").

    python explore/combined/law.py write --split dev        # Mac or GPU: rewrites for doubted n1/n2 claims -> out/law_<split>.json
    python explore/combined/law.py report --split dev       # CPU -> law_dev.json, law_parameters.json
    --split test: COCO test after the freeze -> results/lcr_law_test.json; --split rehearsal: the test path on cocodev, on the GPU machine
"""
import argparse
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import compare as C  # noqa: E402
import dev as V  # noqa: E402
import gatekeeper as K_  # noqa: E402
import ladder as L  # noqa: E402
import named as N  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

G, P, OUT, SOURCES = L.G, N.P, HERE / "out", ("beam", "git", "n1", "n2")
SUFFIX = dict(beam="", git="-git", n1="-n1", n2="-n2")


def shards(split):
    return dict(test=[f"coco{k}" for k in range(5)], fit=[f"cocofit{k}" for k in range(3)]).get(split, ["cocodev0", "cocodev1"])


def doubts(src, metric, gate, split="dev"):
    """Claims of the drafts of one source with P(right) of the frozen gate. Shares over 50 draws belong to the image."""
    T, rows = [], {}
    for s in shards(split):
        stem = f"A_{s}{SUFFIX[src]}_lcr4"; part = cache.load_json(P / f"{stem}.json"); share = {i: v["sample"] for i, v in cache.load_json((N.DRAWS50 if split == "dev" else P) / f"A_{s}_lcr4_cons.json").items()}
        truth = {r["id"]: metric.ground_truth(coco.row(r["id"])["objects"], coco.row(r["id"])["captions"]) for r in part}
        T += K_.add_learned(V.claims_of(part, cache.load_json(P / f"{stem}_capsig.json"), share, {}, truth, metric), f"{s}{SUFFIX[src]}"); rows.update({r["id"]: r for r in part})
    return T, K_.p_right(gate, T), rows


def doubts_fit(src, metric, gate=None):
    """cocofit n1/n2 drafts under the adopted gate, which was fitted on beam drafts only; shares over the first 50 draws."""
    G.SOURCES = (SUFFIX[src],); T = G.load(); hits = {i: v["hits"] for k in range(3) for i, v in cache.load_json(P / f"A_cocofit{k}_lcr4_cons100.json").items()}; gate = gate or K_.gate("clean")
    share = [sum(map(int, hits[t["id"]].get(t["cls"], "0")[:50])) / 50 for t in T]; rows = {r["id"]: r for k in range(3) for r in cache.load_json(P / f"A_cocofit{k}{SUFFIX[src]}_lcr4.json")}
    T = [dict(t, share=s) for t, s in zip(T, share)]
    for k in range(3):
        K_.add_learned([t for t in T if t["id"].startswith(f"cocofit{k}_")], f"cocofit{k}{SUFFIX[src]}")
    return T, K_.p_right(gate, T), rows


def fit_beam(metric, gate):
    """cocofit beam claims with out-of-fold P(right) under the recipe of `gate`."""
    T, p, rows = N.gated("fit", metric)
    if "learned" not in gate["features"]:
        return T, p, rows
    for k in range(3):
        K_.add_learned([t for t in T if t["id"].startswith(f"cocofit{k}_")], f"cocofit{k}")
    has = np.array([not np.isnan(t["learned"]) for t in T]); X = np.nan_to_num(np.array([[t[f] for f in gate["features"]] for t in T], float)); y = np.array([t["right"] for t in T]); ids, g = np.unique([t["id"] for t in T], return_inverse=True); q = np.zeros(len(y)); fold = np.random.default_rng(415).integers(0, 5, len(ids))[g]
    for k in range(5):
        m = fold != k; q[~m] = G.predict(G.fit(X[m & has], y[m & has], np.zeros((m & has).sum(), int), [0]), X[~m])
    return T, np.where(has, q, p), rows


def write(split):
    import torch
    import zoomed as Z
    from lcr import subtract
    from lcr.captioner import Captioner
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); gate = K_.gate(); cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt")); out = {}
    for src in ("n1", "n2") if split in ("dev", "fit") else ("git", "n1", "n2"):
        T, p, rows = doubts_fit(src, metric, gate) if split == "fit" else doubts(src, metric, gate, split); todo = C.worst(T, p); N.fetch(todo); print(src, len(todo), flush=True)
        for n, (i, j) in enumerate(todo.items()):
            from lcr import data
            r, c = rows[i], T[j]["cls"]; claim = next(x for x in r["claims"] if x["cls"] == c); im = data.load_image(i); full = Z.encode(cap, [im])
            z = Z.encode(cap, [Z.crop(im, Z.square(Z.boxes(r, claim, im.size, Z.MARGIN)[0]["look"], im.size, Z.MARGIN))]); ids = [cap.bos, *cap.tok(" ".join(Z.locked(r["draft"], c)).replace("tshirt", "t - shirt"), add_special_tokens=False)["input_ids"]]
            out[f"{src}|{i}|{c}"] = dict(re_look=Z.finish(cap, torch.cat([full, z], 1), [ids])[0], cut=subtract.subtract(r["draft"], c, lambda t: subtract.fluency(cap, full.float(), t)))
            if n % 40 == 0:
                print(n, flush=True)
    cache.save_json(out, OUT / f"law_{split}.json")


def expected_gain(p, todo, a, b, images):
    """U the gate expects of its own edits, from its probabilities alone: no label, no error rate. p: P(right)."""
    return float(100 * sum((1 - p[j]) * a - p[j] * b for j in todo.values()) / images)


def draws(K, k, n=2000):
    """a, b, TPR and FPR redrawn with the sampling error of the cocofit counts they come from."""
    r = np.random.default_rng(416); return r.normal(K["a"], K["a_se"], n), r.normal(K["b"], K["b_se"], n), r.binomial(k["n_wrong"], k["tpr"], n) / k["n_wrong"], r.binomial(k["n_right"], k["fpr"], n) / k["n_right"]


def reading(R, key):
    """Pre-registered: at least three differences include 0, the order of the two noisy sources is right, and it beats a constant by half."""
    err = lambda q: float(np.mean([abs(R[s]["U"] - q(s)) for s in SOURCES])); mae, const = err(lambda s: R[s][key]), err(lambda s: R["constant"])
    out = dict(covers=sum(R[s][f"{key}_difference"][0] <= 0 <= R[s][f"{key}_difference"][1] for s in SOURCES), order=R["n2"]["U"] > R["n1"]["U"] > max(R["beam"]["U"], R["git"]["U"]), mae=mae, mae_constant=const, positive=min(R["n1"]["ci95"][0], R["n2"]["ci95"][0]) > 0)
    return dict(out, holds=bool(out["covers"] >= 3 and out["order"] and out["positive"] and mae < const / 2))


def test_texts(src, split):
    """Beam drafts use the rewrites of zoomed.py, the others those of `write`."""
    if src != "beam":
        return lambda i, c: LAW[f"{src}|{i}|{c}"]
    Z = {i: q for s in shards(split) for i, q in cache.load_json(OUT / f"zoomed_{s}.json").items()}; return lambda i, c: Z[i][c]


LAW = {}
STEPS = ("re_look", "cut", "retell")                                       # as final.py


def told(split):
    """{source|image|class: caption} of the last step, retell.py. Fit and dev keep every source in one file; elsewhere the beam drafts have those of final.py."""
    R = {k: v["retell"] for k, v in cache.load_json(OUT / f"retell_law_{split}.json").items()}
    for s in shards(split) if split in ("rehearsal", "test") else ():
        R |= {f"beam|{k}": v["retell"] for k, v in cache.load_json(OUT / f"retell_{s}.json").items()}
    return R


def texts_beam_git(src):
    X = cache.load_json(OUT / "named_texts.json"); s = dict(beam="dev", git="git")[src]; cut = {}
    for n in L.names(s):
        for f, get in ((HERE.parent / "zoom" / "out" / f"zoom_{n}.json", lambda v: v["text"]), (OUT / f"zoomed_{n}.json", lambda v: v)):
            for i, q in (cache.load_json(f) if f.exists() else {}).items():
                for c, v in q.items():
                    cut.setdefault((i, c), get(v).get("cut"))
    return lambda i, c: dict(re_look=X[f"{s}|{i}|{c}"]["re_look"], cut=cut.get((i, c)))


def parameters(ev, metric):
    """TPR and FPR per draft source (cocofit, out-of-fold for beam's gate; the gate never saw n1/n2), a and b pooled over all doubted cocofit claims (beam out of fold, n1, n2)."""
    gate = K_.gate(); T, p, rows = fit_beam(metric, gate); y = np.array([t["right"] for t in T]); X = cache.load_json(OUT / "named_texts.json"); drafts = {i: r["draft"] for i, r in rows.items()}; man = {i: coco.row(i) for i in drafts}; cut = {}
    for n in L.names("fit"):
        for i, q in cache.load_json(HERE.parent / "zoom" / "out" / f"zoom_{n}.json").items():
            for c, v in q.items():
                cut[i, c] = v["text"].get("cut")
    todo = C.worst(T, p); R0 = told("fit"); W = cache.load_json(OUT / "law_fit.json"); cap = drafts | {i: C.cascade(drafts[i], T[j]["cls"], dict(W.get(f"beam|{i}|{T[j]['cls']}") or dict(X[f"fit|{i}|{T[j]['cls']}"], cut=cut.get((i, T[j]["cls"]))), retell=R0.get(f"beam|{i}|{T[j]['cls']}")), STEPS) for i, j in todo.items()}
    u = dict(zip(drafts, C.utility(ev["score_captions"](cap, drafts, man, metric)) / 100)); first = dict(u); won, lost = [u[i] for i, j in todo.items() if not y[j]], [-u[i] for i, j in todo.items() if y[j]]; by = dict(beam=[len(won), float(np.mean(won)), len(lost), float(np.mean(lost))])
    rate = lambda T, y, todo: dict(tpr=sum(not y[j] for j in todo.values()) / int((~y).sum()), fpr=sum(bool(y[j]) for j in todo.values()) / int(y.sum()), pi=float((~y).mean()), claims_per_image=len(y) / 3000, n_wrong=int((~y).sum()), n_right=int(y.sum()))
    R = dict(beam=rate(T, y, todo)); W = {k: dict(v, retell=R0.get(k)) for k, v in W.items()}
    for src in ("n1", "n2"):
        Q, q, rows = doubts_fit(src, metric, gate); yq = np.array([t["right"] for t in Q]); todo = C.worst(Q, q); R[src] = rate(Q, yq, todo); drafts = {i: r["draft"] for i, r in rows.items()}
        cap = drafts | {i: C.cascade(drafts[i], Q[j]["cls"], W[f"{src}|{i}|{Q[j]['cls']}"], STEPS) for i, j in todo.items()}; u = dict(zip(drafts, C.utility(ev["score_captions"](cap, drafts, {i: coco.row(i) for i in drafts}, metric)) / 100))
        w, l = [u[i] for i, j in todo.items() if not yq[j]], [-u[i] for i, j in todo.items() if yq[j]]; by[src] = [len(w), float(np.mean(w)), len(l), float(np.mean(l))]; won += w; lost += l
    print("a and b by source [n wrong, a, n right, b]:", {k: [round(x, 2) for x in v] for k, v in by.items()}); R["git"] = dict(R["beam"]); return dict(a=float(np.mean(won)), b=float(np.mean(lost)), a_se=float(np.std(won) / len(won) ** .5), b_se=float(np.std(lost) / len(lost) ** .5), constant_U=float(100 * sum(first.values()) / 3000), n=[len(won), len(lost)], by_source=by, **R)


def report(split):
    dst = config.RESULTS / f"lcr_law_{split}.json" if split != "dev" else HERE / "law_dev.json"
    if split == "test" and dst.exists():
        raise SystemExit(f"{dst} exists: this data was already read once")
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = runpy.run_path(str(config.ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair"); K = parameters(ev, metric) if split == "dev" else cache.load_json(HERE / "law_parameters.json"); split == "dev" and cache.save_json(K, HERE / "law_parameters.json"); print({k: v for k, v in K.items() if k != "by_source"})
    gate, R, inside = K_.gate(), {}, 0; LAW.update(cache.load_json(OUT / f"law_{split}.json")); again = told(split); from final import complete
    for src in SOURCES:
        T, p, rows = doubts(src, metric, gate, split); y = np.array([t["right"] for t in T]); todo = C.worst(T, p); drafts = {i: r["draft"] for i, r in rows.items()}; man = {i: coco.row(i) for i in drafts}; get = texts_beam_git(src) if split == "dev" and src in ("beam", "git") else test_texts(src, split)
        if split == "dev":                                                # claims that only the learned Check doubts were edited later (stack_edits.py)
            old, get = get, lambda i, c, s=src, old=get: LAW.get(f"{s}|{i}|{c}") or old(i, c)
        complete({(i, T[j]["cls"]): dict(get(i, T[j]["cls"]), **({"retell": 1} if f"{src}|{i}|{T[j]['cls']}" in again else {})) for i, j in todo.items()}, [(i, T[j]["cls"]) for i, j in todo.items()])
        cap = drafts | {i: C.cascade(drafts[i], T[j]["cls"], dict(get(i, T[j]["cls"]), retell=again.get(f"{src}|{i}|{T[j]['cls']}")), STEPS) for i, j in todo.items()}; m = ev["score_captions"](cap, drafts, man, metric); d = ev["score_captions"](drafts, drafts, man, metric).sum(0); u = C.utility(m); s = m.sum(0); n = len(u)
        w = np.random.default_rng(415).multinomial(n, np.full(n, 1 / n), 2000) / n; lo, hi = np.quantile(w @ u, [.025, .975]); k, pi, c = K[src], float((~y).mean()), len(y) / n; pred = 100 * c * (pi * k["tpr"] * K["a"] - (1 - pi) * k["fpr"] * K["b"]); ok = bool(lo <= pred <= hi); inside += ok; free = expected_gain(p, todo, K["a"], K["b"], n)
        A, B, tp, fp = draws(K, k); wrong = sum(1 - p[j] for j in todo.values()); right = sum(p[j] for j in todo.values()); band = lambda q: np.quantile(w @ u - q, [.025, .975]).round(3).tolist()
        gap = dict(predicted_difference=band(100 * c * (pi * tp * A - (1 - pi) * fp * B)), label_free_difference=band(100 * (wrong * A - right * B) / n))
        R[src] = dict(pi=pi, predicted=float(pred), U=float(u.mean()), ci95=[float(lo), float(hi)], inside=ok, **gap, label_free=free, label_free_inside=bool(lo <= free <= hi), doubted=len(todo), doubted_wrong=int(sum(not y[j] for j in todo.values())), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])], CHAIR_i=[float(100 * d[2] / d[1]), float(100 * s[2] / s[1])])
        print(src, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in R[src].items()})
    order = [sorted(SOURCES, key=lambda s: R[s][k]) for k in ("predicted", "U")]; R["same order"] = order[0] == order[1]; R["error rate order"] = sorted(SOURCES, key=lambda s: R[s]["pi"]) == order[1]; R["inside"] = inside; k = sum(R[s]["label_free_inside"] for s in SOURCES); R["label-free confirmed"] = k >= 3 and sorted(SOURCES, key=lambda s: R[s]["label_free"]) == order[1]; print("label-free inside", k, "confirmed:", R["label-free confirmed"]); R["confirmed"] = inside >= 3 and R["error rate order"] and min(R["n1"]["ci95"][0], R["n2"]["ci95"][0]) > 0; print("order", order, "inside", inside, "confirmed:", R["confirmed"]); R["constant"] = K["constant_U"]; R["reading"] = {q: reading(R, q) for q in ("predicted", "label_free")}; print("NEW READING", R["reading"]); cache.save_json(R, dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["write", "report"]); ap.add_argument("--split", default="dev", choices=["fit", "dev", "rehearsal", "test"]); a = ap.parse_args(); coco.register(); config.require_frozen(*shards(a.split)); dict(write=write, report=report)[a.cmd](a.split)
