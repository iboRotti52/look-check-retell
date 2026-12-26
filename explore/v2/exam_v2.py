"""The test of version two. It reads the same pictures as version one, before any score of either was looked at (protocol, "Mühür kuralı").
    freeze --system infill            Mac, once: which row is version two, and the fingerprints of everything that decides it -> results/v2_frozen.json
    check                             machine: the files are the frozen ones
    make | read [--rehearse]          Mac: blind rounds against version one, one fresh judge per TAG_view
    score | texts [--rehearse]        Mac, after exam_witness.py score: U, CHAIR_i, CIDEr next to version one -> results/v2_exam*.json; captions for the blind judge and the human round
Machine: bash colab/run_v2_test.sh"""
import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), *(str(ROOT / d) for d in ("explore/learned", "explore/combined", "scripts", ""))]
FROZEN = ROOT / "results/v2_frozen.json"; SYSTEMS = ("infill", "infill+", "union", "dpo:chain", "dpo:infill", "dpo:union", "dpo3:chain", "dpo3:infill", "dpo3:union")
files = lambda system: [f"explore/v2/{n}.py" for n in ("infill", "taught", "exam_v2")] + ["colab/run_v2_test.sh", "explore/learned/witness_system.py"] + ([f"data/cache/ckpt/teach_{system.split(':')[0]}.pt"] if ":" in system else [])
digest = lambda system: {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files(system)}


def freeze(a):
    if FROZEN.exists():
        raise SystemExit("version two is already frozen")
    assert a.system in SYSTEMS and not (ROOT / "results/lcr_exam_witness.json").exists() and not (ROOT / "results/lcr_exam_coco.json").exists(), "version one has already been read"
    FROZEN.write_text(json.dumps(dict(date=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), system=a.system, protocol="docs/RETELL_S4_PROTOKOL.md", sha256=digest(a.system)), indent=1)); print("frozen:", a.system)


def check(a=None):
    f = json.loads(FROZEN.read_text()); now = digest(f["system"]); bad = [k for k in now if now[k] != f["sha256"].get(k)]
    if bad:
        raise SystemExit(f"changed since version two was frozen: {bad}")
    return f["system"]


def collect(stems, system):
    """Rows of version one and the frozen row of version two, "V2"."""
    import exam_witness as W
    import infill as I
    import taught
    S = W.collect(stems); name, row = system.split(":") if ":" in system else ("", system); I.S.OUT = W.WS.OUT; base = W.WS.OUT.parents[0]; V = {}
    if name:
        I.S.OUT, I.OUT = base / f"chain_{name}", base / f"v2_{name}"
    else:
        I.OUT = base / "v2"
    try:
        for s in stems:
            V.update(I.rows(s)[row])
    finally:
        I.S.OUT = W.WS.OUT
    assert set(V) == set(S["B0"]); return S | {"V2": V}


def score(a):
    import numpy as np

    import exam_witness as W
    from compare import utility
    from lcr import cache, chair, coco, config, data, metrics
    coco.register(); W.source(a.rehearse); system = a.system if a.rehearse else check(); out = ROOT / f"results/v2_exam{'_rehearsal' if a.rehearse else ''}.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    S = collect(W.SPLITS[a.rehearse], system); R = dict(system=system, coco=W.X.coco_scores(S)); M = {i: coco.row(i) for i in S["B0"]}; metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = W.X.runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair")["score_captions"]; u = {k: utility(ev(S[k], S["B0"], M, metric)) for k in ("V2", "T", "LCR")}; n = len(M); w = np.random.default_rng(415).multinomial(n, np.full(n, 1 / n), 5000) / n
    for k in ("T", "LCR"):
        d = u["V2"] - u[k]; R[f"U: V2 - {k}"] = [round(float(d.mean()), 3), *np.quantile(w @ d, [.025, .975]).round(3).tolist()]
    for s in W.FLICKR[a.rehearse]:
        if ":" in system and s.endswith("-git"):
            continue
        S = collect([s], system); ref = {i: data.references(i) for i in S["B0"]}; R[s] = {k: round(float(metrics.caption_scores(c, ref)["CIDEr"]), 4) for k, c in S.items()}; (W.WS.OUT / f"v2_captions_{s}.json").write_text(json.dumps(S))
    cache.save_json(R, out); print({k: v for k, v in R.items() if k.startswith("U:")}); [print(k, {q: r[q] for q in ("U", "CHAIR_i", "CIDEr", "removed", "added")}) for k, r in R["coco"].items()]; [print(s, R[s]) for s in R if s in W.FLICKR[a.rehearse]]


def texts(a):
    """{picture: {arm: caption}} of the Flickr8k pictures for human.py and the blind judge."""
    import exam_witness as W
    from lcr import coco
    coco.register(); W.source(a.rehearse); system = a.system if a.rehearse else check(); S = collect(W.FLICKR[a.rehearse][:1], system); f = W.WS.OUT / "human_texts.json"; f.write_text(json.dumps({i: {k: S[k][i] for k in ("B0", "LCR", "T", "V2")} for i in S["B0"]})); print(f)


PAIRS, MOST = (("V2", "B0"), ("V2", "T"), ("V2", "LCR")), 100


def judge_rounds(r):
    """Scores where version two and version one differ (the registered comparison), and a count of faults on the random Flickr8k pictures of version one's count."""
    import exam_witness as W
    n = "rehearse" if r else "test"; return {f"final_v2_{n}_ours": W.FLICKR[r][:1], f"final_v2_{n}_git": W.FLICKR[r][1:], f"final_v2_{n}_coco": W.SPLITS[r], f"all_v2_{n}_faults": W.FLICKR[r][:1]}


def make(a):
    import shutil

    import exam_witness as W
    import named
    from lcr import cache, coco
    coco.register(); W.source(a.rehearse); system = a.system if a.rehearse else check(); E, fetch = W.E, named.fetch; named.fetch = lambda ids: fetch(E.from_coco(ids)); R = judge_rounds(a.rehearse)
    if there := [t for t in R if (ROOT / "output/judge" / t).exists()]:
        raise SystemExit(f"already made: {there}")
    for tag, stems in R.items():
        if ":" in system and tag.endswith("_git"):
            continue
        T, f = {}, tag.startswith("all_")
        for s in stems:
            S = collect([s], system); T |= {f"{s}|{i}": {k: S[k][i] for k in (("B0", "T", "V2") if f else ("B0", "T", "LCR", "V2"))} for i in S["B0"]}
        Q = E.sample(T, W.FAULTS) if f else E.sample({k: v for k, v in T.items() if v["V2"] != v["T"]}, MOST); q = W.WS.OUT / f"judge_{tag}.json"; cache.save_json(Q, q); W.J.make(tag, str(q), *next(iter(Q.values()))); o = ROOT / "output/judge" / tag; v = o.with_name(f"{tag}_view"); shutil.copytree(o / "sheets", v / "sheets"); m = len(cache.load_json(o / "key.json")["items"])
        (v / "JUDGE.md").write_text((ROOT / "explore/learned" / ("FAULTS.md" if f else "JUDGE.md")).read_text().rstrip() + "\n\n" + E.RULES + (E.FAULT_RULES if f else E.SCORE_RULES).replace("LAST", str(m))); print("judge:", v, m, "images; V2 differs from T in", sum(t["V2"] != t["T"] for t in T.values()), "of", len(T))


def read(a):
    import numpy as np

    import exam_witness as W
    from lcr import cache
    W.source(a.rehearse); O, Q, F = {}, {}, W.F
    for tag in judge_rounds(a.rehearse):
        d = ROOT / "output/judge" / tag
        if not d.exists():
            continue
        W.E.collect_labels(tag)
        if tag.startswith("final_"):
            Q[tag] = F.rows(tag[6:]); O[tag] = F.read(Q[tag], PAIRS)
        else:
            K, L = cache.load_json(d / "key.json")["items"], cache.load_json(d / "labels.json"); v = {k: np.array([any(L[str(n + 1)][q["letters"][k]][x] > 0 for x in W.E.KINDS) for n, q in enumerate(K)], float) for k in ("B0", "T", "V2")}; n = len(K); w = np.random.default_rng(415).multinomial(n, np.full(n, 1 / n), 5000) / n
            band = lambda x: [round(100 * float(x.mean()), 1), *(100 * np.quantile(w @ x, [.025, .975])).round(1).tolist()]; O[tag] = dict(captions=n, faulty_percent={k: band(x) for k, x in v.items()}, V2_minus_B0=band(v["V2"] - v["B0"]), V2_minus_T=band(v["V2"] - v["T"]))
    O["Flickr8k together"] = F.read([x for t, q in Q.items() if not t.endswith("coco") for x in q], PAIRS); [print(n, *(f"\n   {k} {v}" for k, v in o.items())) for n, o in O.items()]; cache.save_json(dict(judge="Claude, one fresh agent per round, blind (an AI judge)", rounds=O), ROOT / f"results/v2_exam_judge{'_rehearsal' if a.rehearse else ''}.json")



if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=("freeze", "check", "score", "make", "read", "texts")); p.add_argument("--system", default="infill"); p.add_argument("--rehearse", action="store_true"); a = p.parse_args(); globals()[a.cmd](a)
