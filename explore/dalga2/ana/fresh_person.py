"""The one-person question with its repair on unused pictures (half B; protocol, ""Tek kişi" sorusu").
    python fresh_person.py prep     GPU: records (Look) of GIT's captions of half B about a person among several -> A_B-git_lcr4.json
    python fresh_person.py eye      GPU: the word eye on the pictures with a doubt -> output/fresh_person/eye.npz
    python fresh_person.py sheets | read     CPU, Mac"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/roots/eylem_sayi", "explore/learned", "explore/combined", "")]
import one_person as O  # noqa: E402
from lcr import cache, claims, coco, config, data, pipeline  # noqa: E402

coco.register(); OUT, P = ROOT / "output/fresh_person", config.CACHE / "pipeline"; OUT.mkdir(parents=True, exist_ok=True); STEMS = ("B", "B-git")


def prep():
    from lcr.captioner import Captioner
    dst = P / "A_B-git_lcr4.json"
    if dst.exists():
        return
    B, ids, D = O.people("train"), set(data.ids("B")), cache.load_json(OUT / "git.json"); T = {i: " ".join(claims.words(t)) + " ." for i, t in D.items() if i in ids and len(B.get(i, [])) >= 2 and len(O.questions(t)) >= 2}; cap = Captioner(decoder_weights=str(config.CACHE / "ckpt/decoder_A.pt")); rows = [r for r, _ in pipeline.run_lcr(cap, sorted(T), texts_by_id=T)]; cache.save_json(rows, dst); print(len(rows), "records", rows[0]["draft"])


def eye():
    import rivaleye
    import tagger as T
    import torch
    ids = sorted({i for s in STEMS for i, v in cache.load_json(O.VS.Y.OUT / f"person_{s}.json").items() if "pool" in v}); rivaleye.install(); dev = config.device(); model, cls = T.load(dev); x = T.predict(model, torch.utils.data.DataLoader(T.Images(ids, data.load_image, model.vision.config.image_size), 24, num_workers=4), dev, mirror=True); np.savez_compressed(OUT / "eye.npz", ids=np.array(ids), names=np.array(cls), logits=x.astype(np.float32)); print(len(ids), "pictures")


def belief():
    """one_repair.Belief for these pictures: the object eye's answers for half B are stored, the word eye's come from eye()"""
    import one_repair as R
    z, e = np.load(config.CACHE / "learned/tag_B.npz"), np.load(OUT / "eye.npz"); E = R.Belief.__new__(R.Belief); n = list(map(str, z["names"])); E.seen = {str(i): dict(zip(n, map(float, v))) for i, v in zip(z["ids"], z["logits"])}; E.B, E.metric, E.words = O.VS.Y.E.belief(), R.chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), R.spelling.lexicon()
    y = O.VS.Eye.__new__(O.VS.Eye); y.names = list(map(str, e["names"])); y.at = {w: k for k, w in enumerate(y.names)}; y.p = {str(i): 1 / (1 + np.exp(-x)) for i, x in zip(e["ids"], e["logits"].astype(np.float64))}; y.forms = {}
    for w, k in y.at.items():
        if w[0] != "?" and (v := O.W_lemma(w) if hasattr(O, "W_lemma") else O.VS.W.lemma(w)):
            y.forms.setdefault(v, []).append(k)
    E.eye = y; return E


def repairs(near=True, who=None):
    """{key: (draft, new caption, record)} for doubted captions in which the other questions doubt nothing"""
    import one_repair as R
    E, idf, T = belief(), cache.load_json(ROOT / "explore/learned/say_idf.json"), {}; skipped = [0, 0]
    for s in STEMS:
        for i, v in cache.load_json(O.VS.Y.OUT / f"person_{s}.json").items():
            if "pool" not in v:
                continue
            t = v["draft"]
            if any(E.B(E.seen[i][o]) < .5 for o in set(E.metric.mentions(t)) - {"orange"}) or O.VS.doubt(E.eye, i, t, E.metric):
                skipped[0] += 1; continue
            ok = E.ok(i, t); pool = {x: c["lp"] for x, c in v["pool"].items() if x != t and max(c["fits"]) >= O.GOOD and (near or not c["near"])}; new = R.choose(pool, ok, E.use(i), idf)
            if new:
                T[f"{s}|{i}"] = (t, new, v)
            else:
                skipped[1] += 1
    print("other doubts", skipped[0], "| no believed repair", skipped[1], "| repaired", len(T)); return T


def sheets():
    import shutil

    import exam_judge as X
    import judge_distinct as J
    import named
    T = repairs(); far = repairs(near=False); print("told from Look's person:", sum(v["pool"][n]["near"] for _, n, v in T.values()), "| without that source the same caption:", sum(far.get(k, (0, 0))[1] == n for k, (_, n, _) in T.items())); K = sorted(T); K = [K[k] for k in sorted(np.random.default_rng(415).permutation(len(K))[:160])]; Z = {k: dict(B0=T[k][0], person=T[k][1]) for k in K}; p = OUT / "texts.json"; cache.save_json(Z, p); [print("  ", v["B0"], "=>", v["person"]) for v in list(Z.values())[::max(len(Z) // 16, 1)]]
    named.fetch = lambda ids: None; J.make("fresh_person", str(p), "B0", "person"); o = ROOT / "output/judge/fresh_person"; v = o.with_name("fresh_person_view"); shutil.copytree(o / "sheets", v / "sheets"); n = len(cache.load_json(o / "key.json")["items"]); (v / "JUDGE.md").write_text((X.HERE / "JUDGE.md").read_text().rstrip() + "\n\n" + X.RULES + X.SCORE_RULES.replace("LAST", str(n))); print(n, "images", len(list((v / "sheets").iterdir())), "sheets")


def read():
    K, L = cache.load_json(ROOT / "output/judge/fresh_person/key.json")["items"], json.loads((ROOT / "output/judge/fresh_person_view/labels.json").read_text()); assert all(set(L[str(m + 1)]) == set(k["printed"]) for m, k in enumerate(K)); D = {s: cache.load_json(O.VS.Y.OUT / f"person_{s}.json") for s in STEMS}; R = {}
    z = [(k["id"], L[str(m + 1)][k["letters"]["person"]], L[str(m + 1)][k["letters"]["B0"]], k["key"].split("|")[0], D[k["key"].split("|")[0]][k["id"]]["pool"][k["person"]]["near"], D[k["key"].split("|")[0]][k["id"]]["by_look"]) for m, k in enumerate(K)]
    for name, q in dict(all=lambda x: True, ours=lambda x: x[3] == "B", git=lambda x: x[3] != "B", told_from_the_person=lambda x: x[4], told_from_the_picture=lambda x: not x[4], person_from_look=lambda x: x[5]).items():
        y = [x for x in z if q(x)]
        if not y:
            continue
        d = np.array([a["score"] - b["score"] for _, a, b, *_ in y], float); _, g = np.unique([x[0] for x in y], return_inverse=True); w = np.random.default_rng(415).multinomial(g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), 5000)[:, g]; ab = [sum(x[k]["absent"] for x in y) for k in (2, 1)]
        R[name] = r = dict(n=len(d), better=int((d > 0).sum()), worse=int((d < 0).sum()), tie=int((d == 0).sum()), mean=round(float(d.mean()), 2), ci95=np.quantile(w @ d / np.maximum(w.sum(1), 1), [.025, .975]).round(2).tolist(), absent=ab); print(name, r)
    r = R["all"]; R["gate"] = bool(r["n"] >= 40 and r["better"] >= 2 * r["worse"] and r["ci95"][0] > 0 and r["absent"][1] - r["absent"][0] <= .05 * r["n"]); print("GATE", R["gate"]); cache.save_json(R, HERE / "judged_fresh_person.json")


if __name__ == "__main__":
    dict(prep=prep, eye=eye, sheets=sheets, read=read)[sys.argv[1]]()
