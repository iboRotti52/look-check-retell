"""Reads the test of the main system, the word-by-word chain ("V3"), next to the objects-only version ("OBJ"), version two ("V2", the whole caption first), version one ("T"), the taught Check ("LCR") and the draft ("B0"). Mac; all archives unpacked in output/exam_test.
    score | make | read | texts [--rehearse]      results/v3_exam*.json; blind rounds, one fresh judge per TAG_view; captions for the human round
Rehearsal: development pictures. A version that is missing in the archives is left out and said so."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), *(str(ROOT / d) for d in ("explore/v2", "explore/learned", "explore/combined", "scripts", ""))]
import exam_v2 as V  # noqa: E402
import exam_witness as W  # noqa: E402

PAIRS, MOST = [("V3", "B0"), ("V3", "OBJ"), ("V3", "V2"), ("V3", "LCR")], 100; out = lambda r, x="": ROOT / f"results/v3_exam{x}{'_rehearsal' if r else ''}.json"
FLICKR = {False: W.FLICKR[False], True: ["validation"]}                         # the development run has no GIT drafts


def version(stems, system):
    """exam_v2.collect leaves the folder of the other chain behind (its two names are the same module): put it back."""
    home = W.WS.OUT
    try:
        return V.collect(stems, system)
    finally:
        W.WS.OUT = home


def collect(stems):
    S = version(stems, "placed:union"); S["V3"] = S.pop("V2")
    for name, system in (("OBJ", "objects:union"), ("V2", "union")):
        try:
            S[name] = version(stems, system)["V2"]
        except (KeyError, FileNotFoundError, SystemExit) as e:
            print(name, "is not complete:", str(e)[:80])
    return S


def start(a):
    from lcr import coco
    coco.register(); W.source(a.rehearse)
    if not a.rehearse:
        W.config.require_frozen(*W.SPLITS[False], "test"); W.X.check_frozen(); V.check()


def score(a):
    import placed as P
    from compare import utility
    from lcr import cache, chair, coco, data, metrics
    if out(a.rehearse).exists():
        raise SystemExit(f"{out(a.rehearse)} exists")
    S = collect(W.SPLITS[a.rehearse]); R = dict(system="placed:union", coco=W.X.coco_scores(S)); M = {i: coco.row(i) for i in S["B0"]}; metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = W.X.runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair")["score_captions"]; u = {k: utility(ev(S[k], S["B0"], M, metric)) for k in ("V3", "OBJ", "V2", "T", "LCR") if k in S}; n = len(M); w = np.random.default_rng(415).multinomial(n, np.full(n, 1 / n), 5000) / n
    for k in [k for k in u if k != "V3"]:
        d = u["V3"] - u[k]; R[f"U: V3 - {k}"] = [round(float(d.mean()), 3), *np.quantile(w @ d, [.025, .975]).round(3).tolist()]
    home = W.WS.OUT; P.S.OUT = home.parents[0] / "chain_placed"; P.HERE = P.S.OUT; P.report(argparse.Namespace(names=W.SPLITS[a.rehearse])); R["look"] = cache.load_json(P.S.OUT / "places.json"); D = P.S.merged("doubt"); I0 = P.S.load(P.S.OUT / "items.json"); R["doubt"] = {s: dict(captions=len(c), doubted=sum(D[f"{i}|{t}"]["wrong"] > 0 for i, t in c.items())) for s, c in I0.items()}; P.S.OUT = home
    for s in FLICKR[a.rehearse]:
        S = collect([s]); ref = {i: data.references(i) for i in S["B0"]}; R[s] = {k: round(float(metrics.caption_scores(c, ref)["CIDEr"]), 4) for k, c in S.items()}
    cache.save_json(R, out(a.rehearse)); [print(k, v) for k, v in R.items() if k not in ("coco",)]; [print(k, {q: r[q] for q in ("U", "CHAIR_i", "CIDEr", "changed", "removed", "added")}) for k, r in R["coco"].items() if k in ("B0", "V3", "OBJ", "V2", "T", "LCR")]


def rounds(r):
    n = "rehearse" if r else "test"; return {f"final_v3_{n}_ours": FLICKR[r][:1], f"final_v3_{n}_git": FLICKR[r][1:], f"final_v3_{n}_coco": W.SPLITS[r], f"all_v3_{n}_faults": FLICKR[r][:1]}


def make(a):
    import named
    from lcr import cache
    E, fetch = W.E, named.fetch; named.fetch = lambda ids: fetch(E.from_coco(ids)); R = {t: s for t, s in rounds(a.rehearse).items() if s}
    if there := [t for t in R if (ROOT / "output/judge" / t).exists()]:
        raise SystemExit(f"already made: {there}")
    for tag, stems in R.items():
        T, f = {}, tag.startswith("all_")
        for s in stems:
            S = collect([s]); T |= {f"{s}|{i}": {k: S[k][i] for k in ("B0", "LCR", "V2", "OBJ", "V3") if k in S} for i in S["B0"]}
        Q = E.sample(T, W.FAULTS) if f else E.sample({k: v for k, v in T.items() if v["V3"] != v["B0"] or v["V3"] != v.get("OBJ", v["B0"]) or v["V3"] != v.get("V2", v["B0"])}, MOST); q = W.WS.OUT / f"judge_{tag}.json"; cache.save_json(Q, q); W.J.make(tag, str(q), *next(iter(Q.values()))); o = ROOT / "output/judge" / tag; v = o.with_name(f"{tag}_view"); shutil.copytree(o / "sheets", v / "sheets"); m = len(cache.load_json(o / "key.json")["items"])
        (v / "JUDGE.md").write_text((ROOT / "explore/learned" / ("FAULTS.md" if f else "JUDGE.md")).read_text().rstrip() + "\n\n" + E.RULES + (E.FAULT_RULES if f else E.SCORE_RULES).replace("LAST", str(m))); print("judge:", v.name, m, "images", len(list((v / "sheets").iterdir())), "sheets")


def read(a):
    from lcr import cache
    O, Q, F = {}, {}, W.F
    for tag in rounds(a.rehearse):
        d = ROOT / "output/judge" / tag
        if not d.exists():
            continue
        W.E.collect_labels(tag); K, L = cache.load_json(d / "key.json")["items"], cache.load_json(d / "labels.json"); arms = list(K[0]["letters"])
        if tag.startswith("final_"):
            Q[tag] = F.rows(tag[6:]); O[tag] = F.read(Q[tag], [p for p in PAIRS if p[1] in arms])
        else:
            v = {k: np.array([any(L[str(n + 1)][q["letters"][k]][x] > 0 for x in W.E.KINDS) for n, q in enumerate(K)], float) for k in arms}; n = len(K); w = np.random.default_rng(415).multinomial(n, np.full(n, 1 / n), 5000) / n
            band = lambda x: [round(100 * float(x.mean()), 1), *(100 * np.quantile(w @ x, [.025, .975])).round(1).tolist()]; O[tag] = dict(captions=n, faulty_percent={k: band(x) for k, x in v.items()}, **{f"V3_minus_{k}": band(v["V3"] - v[k]) for k in arms if k != "V3"})
    q = [x for t, r in Q.items() if not t.endswith("coco") for x in r]; O["Flickr8k together"] = F.read(q, [p for p in PAIRS if p[1] in q[0][2]]); [print(n, *(f"\n   {k} {v}" for k, v in o.items())) for n, o in O.items()]; cache.save_json(dict(judge="Claude, one fresh agent per round, blind (an AI judge)", rounds=O), out(a.rehearse, "_judge"))


def texts(a):
    S = collect(FLICKR[a.rehearse][:1]); f = W.WS.OUT / "human_texts.json"; f.write_text(json.dumps({i: {k: S[k][i] for k in ("B0", "LCR", "V2", "V3") if k in S} for i in S["B0"]})); print(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=("score", "make", "read", "texts")); p.add_argument("--rehearse", action="store_true"); a = p.parse_args(); start(a); globals()[a.cmd](a)
