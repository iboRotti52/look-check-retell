"""The naming executor on the claims that matter (protocol, "Adlandıran Retell"). Mac: `score`, then `write`, one small model job at a time; `report` on CPU.

    python explore/combined/named.py score | write | report      # -> explore/combined/out/named_{scores.npz,texts.json}, named.json
Claims: COCO-wrong ones and those the 50-draw gate doubts, on cocofit (out of fold), BLIP dev and GIT dev.
"""
import json
import runpy
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; E = HERE.parent
sys.path[:0] = [str(HERE), str(E / "second_look"), str(E / "zoom"), str(E / "cem"), str(E / "evidence"), str(HERE.parents[1]), str(HERE.parents[1] / "scripts")]
import compare as C  # noqa: E402
import ladder as L  # noqa: E402
from human_gate import coco_object  # noqa: E402
from lcr import cache, chair, claims, coco, config, data, naming  # noqa: E402

P, OUT, SETS, N_CENTRE = config.CACHE / "pipeline", HERE / "out", ("fit", "dev", "git"), 400
DRAWS50 = config.ROOT / "data" / "cache" / "pipeline" / "draws50"          # cocodev shares over 50 draws, from the second rehearsal


def gated(split, metric):
    """Claims with P(right) of the 50-draw gate: out of fold on cocofit, the adopted gate elsewhere."""
    G, out = L.G, []
    if split == "fit":
        G.SOURCES = ("",); T = G.load(); hits = {(i, c): h for k in range(3) for i, v in cache.load_json(P / f"A_cocofit{k}_lcr4_cons100.json").items() for c, h in v["hits"].items()}
        for t in T:
            t["share"] = sum(map(int, hits[t["id"], t["cls"]][:50])) / 50
        X = np.array([[t[f] for f in G.BASE] for t in T], float); y = np.array([t["right"] for t in T]); ids, img = np.unique([t["id"] for t in T], return_inverse=True)
        fold, p = np.random.default_rng(415).integers(0, 5, len(ids))[img], np.zeros(len(y))
        for g in range(5):
            m = fold != g; p[~m] = G.predict(G.fit(X[m], y[m], np.zeros(m.sum(), int), [0]), X[~m])
    else:
        T, _ = L.claims_and_p(split); cons = {i: v["sample"] for k in range(2) for i, v in cache.load_json(DRAWS50 / f"A_cocodev{k}_lcr4_cons.json").items()}; gate = cache.load_json(HERE / "gate_clean.json")
        for t in T:
            t["share"] = cons[t["id"]].get(t["cls"], 0.)
        p = G.predict(gate, np.array([[t[f] for f in gate["features"]] for t in T], float))
    rows = {r["id"]: r for n in L.names(split) for r in cache.load_json(P / f"A_{n}_lcr4.json")}
    for t in T:
        t["claim"] = next(c for c in rows[t["id"]]["claims"] if c["cls"] == t["cls"]); t["obj"] = coco_object(rows[t["id"]]["draft"], t["claim"], metric)
    return T, p, rows


def fetch(ids):
    def one(i):
        f = coco.IMAGES / coco.row(i)["file"]
        if not f.exists():
            f.write_bytes(urllib.request.urlopen("http://images.cocodataset.org/val2014/" + f.name, timeout=60).read())
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(one, set(ids)))


def wanted(metric):
    return {s: [t for t, q in zip(T, p) if q < .5 or not t["right"]] for s in SETS for T, p, _ in [gated(s, metric)]}


def score():
    from second_look import batches, best_logits, control_box, crop_box
    from lcr import check
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); W = wanted(metric); T = L.G.load(); rows = {r["id"]: r for n in L.names("fit") for r in cache.load_json(P / f"A_{n}_lcr4.json")}
    pick = [T[j] for j in np.random.default_rng(416).permutation(len(T))[:N_CENTRE]]                                                      # class centres: other-place crops, no label
    jobs, key, rng = [], [], np.random.default_rng(config.SEED); fetch([t["id"] for s in SETS for t in W[s]] + [t["id"] for t in pick])
    for s, t in [("centre", dict(t, claim=next(c for c in rows[t["id"]]["claims"] if c["cls"] == t["cls"]))) for t in pick] + [(s, t) for s in SETS for t in W[s]]:
        w, h = data.load_image(t["id"]).size; a = crop_box(t["claim"]["rec_att"]["regions"][0]["box"], w, h); b, _ = control_box(a, w, h, rng)
        for v, q in ((0, a), (1, b))[s == "centre":]:
            jobs.append((t["id"], q)); key.append((s, t["id"], t["cls"], v))
    det = check.Detector(); q = det.text_embeddings([naming.WORD.get(n, n) for n in naming.NAMES]); res = []
    for chunk, ims in batches(jobs, 8, lambda j: data.load_image(j[0]).crop(tuple(int(round(v)) for v in j[1]))):
        res += [best_logits(p, q) for p in det.proposals(ims)]
        if len(res) % 200 < 8:
            print(len(res), "/", len(jobs), flush=True)
    np.savez_compressed(OUT / "named_scores.npz", res=np.array(res), key=np.array(key))


def names_of():
    z = np.load(OUT / "named_scores.npz"); K, R = z["key"], z["res"]; centre = R[K[:, 0] == "centre"].mean(0)
    return {(s, i, c, int(v)): r for (s, i, c, v), r in zip(K, R) if s != "centre"}, centre


def write():
    import torch
    import zoomed as Z
    from lcr.captioner import Captioner
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); W = wanted(metric); S, centre = names_of(); jobs, out = {}, {}
    cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt")); ids = lambda ws: [cap.bos, *cap.tok(" ".join(ws).replace("tshirt", "t - shirt"), add_special_tokens=False)["input_ids"]]
    for s in SETS:
        rows = {r["id"]: r for n in L.names(s) for r in cache.load_json(P / f"A_{n}_lcr4.json")}
        for t in W[s]:
            d, k = rows[t["id"]]["draft"], f"{s}|{t['id']}|{t['cls']}"; ws = claims.words(d); at = next(c.index for c in claims.extract_from_words(ws) if c.cls == t["cls"]); out[k] = {}
            todo = {"re_look": Z.locked(d, t["cls"])}
            for v, tag in ((0, "named"), (1, "named_ctrl")):
                n = naming.name(S[s, t["id"], t["cls"], v], t["obj"], centre); out[k][f"{tag}_as"] = n
                if n:
                    todo[tag] = naming.prefix(ws, at, n)
            for tag, pre in todo.items():
                x = ids(pre); jobs.setdefault(len(x), []).append((k, tag, t, rows[t["id"]], x))
    done = 0
    for q in jobs.values():
        for b in range(0, len(q), 16):
            part = q[b:b + 16]; ims = [data.load_image(t["id"]) for _, _, t, _, _ in part]
            look = [Z.crop(im, Z.square(Z.boxes(r, t["claim"], im.size, Z.MARGIN)[0]["look"], im.size, Z.MARGIN)) for (_, _, t, r, _), im in zip(part, ims)]
            for (k, tag, *_), text in zip(part, Z.finish(cap, torch.cat([Z.encode(cap, ims), Z.encode(cap, look)], 1), [x[4] for x in part])):
                out[k][tag] = text
            done += len(part); print(done, flush=True) if done % 160 < 16 else None
    cache.save_json(out, OUT / "named_texts.json")


def apply(draft, cls, t, cut, tag="named"):
    """The named sentence if the detector named another kind and the text is sound, else today's primary."""
    x = t.get(tag)
    if x and not C.broken(x, draft) and cls not in {c.cls for c in claims.extract(x)}:
        return C.words(x)
    return C.cascade(draft, cls, dict(t, cut=cut), L.STEPS["untrained"])


def report():
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = runpy.run_path(str(config.ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair"); X = cache.load_json(OUT / "named_texts.json"); R, U, items, ident = {}, {}, [], []
    for s in SETS:
        T, p, rows = gated(s, metric); drafts = {i: r["draft"] for i, r in rows.items()}; man = {i: coco.row(i) for i in drafts}; cut = {}
        for n in L.names(s):
            for f, get in ((E / "zoom" / "out" / f"zoom_{n}.json", lambda v: v["text"]), (HERE / "out" / f"zoomed_{n}.json", lambda v: v)):
                for i, q in (cache.load_json(f) if f.exists() else {}).items():
                    for c, v in q.items():
                        cut.setdefault((i, c), get(v).get("cut"))
        y = np.array([t["right"] for t in T]); g = lambda t: X[f"{s}|{t['id']}|{t['cls']}"]
        for gate, q in (("real", p), ("perfect", np.where(y, 1., p / 2))):
            todo = C.worst(T, q); per = {}
            for name in ("draft", "primary", "named", "named_ctrl"):
                cap = dict(drafts)
                for i, j in todo.items() if name != "draft" else ():
                    t = g(T[j]); c = T[j]["cls"]; cap[i] = C.cascade(drafts[i], c, dict(t, cut=cut.get((i, c))), L.STEPS["untrained"]) if name == "primary" else apply(drafts[i], c, t, cut.get((i, c)), name)
                m = per[name] = ev["score_captions"](cap, drafts, man, metric); u = C.utility(m); U[gate, s, name] = u; k = m.sum(0); w = np.random.default_rng(415).multinomial(len(u), np.full(len(u), 1 / len(u)), 2000) / len(u)
                if name != "draft":
                    R[f"{gate}/{s}/{name}"] = dict(U=round(float(u.mean()), 3), ci95=np.quantile(w @ u, [.025, .975]).round(2).tolist(), removed=[int(k[7]), int(k[8])], added=[int(k[9]), int(k[10])], CHAIR_i=round(float(100 * k[2] / k[1]), 2)); print(gate, s, f"{name:10s}", R[f"{gate}/{s}/{name}"])
                    if gate == "real" and name != "named_ctrl":
                        for i, j in todo.items():
                            items.append((s, i, T[j]["cls"], name, C.words(cap[i]), C.words(drafts[i]), g(T[j]).get("named_as"), bool(y[j])))
        for t in T:
            if not t["right"]:
                truth = metric.ground_truth(man[t["id"]]["objects"], man[t["id"]]["captions"]); kinds = set(naming.rivals(t["obj"])) & truth
                if kinds:
                    ident.append((g(t)["named_as"] in kinds, g(t)["named_ctrl_as"] in kinds))
    for gate in ("real", "perfect"):
        for a, b in (("named", "primary"), ("named", "named_ctrl")):
            u = np.concatenate([U[gate, s, a] for s in SETS]); v = np.concatenate([U[gate, s, b] for s in SETS]); d = u - v; img = np.concatenate([np.arange(3000), 3000 + np.arange(2000), 3000 + np.arange(2000)])       # dev and GIT share images
            w = np.random.default_rng(415).multinomial(5000, np.full(5000, 1 / 5000), 2000)[:, img]; R[f"{gate}: {a} - {b}"] = [round(float(d.mean()), 3), *np.quantile((w @ d) / w.sum(1), [.025, .975]).round(3).tolist()]; print(gate, a, "-", b, R[f"{gate}: {a} - {b}"], "|", round(float(u.mean()), 3), round(float(v.mean()), 3))
    I = np.array(ident); R["true name among wrong claims with a referent"] = dict(n=len(I), look=int(I[:, 0].sum()), ctrl=int(I[:, 1].sum())); print(R["true name among wrong claims with a referent"])
    by = {}
    for s, i, c, n, text, draft, a, right in items:
        by.setdefault((s, i), dict(split=s, id=i, cls=c, draft=draft, named_as=a, right=right))[n] = text
    diff = [v for v in by.values() if v["primary"] != v["named"]]; cache.save_json(diff, OUT / "named_diff.json"); print(len(by), "doubted,", len(diff), "written differently")
    for v in diff:
        print(f"  {'R' if v['right'] else 'W'} {v['cls']} -> {v['named_as']} | {v['draft']} | P: {v['primary']} | N: {v['named']}")
    cache.save_json(R, HERE / "named.json")


if __name__ == "__main__":
    coco.register(); dict(score=score, write=write, report=report)[sys.argv[1]]()
