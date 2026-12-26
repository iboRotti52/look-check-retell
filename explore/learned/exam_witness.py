"""The plain chain with the ready-made witness (witness_system.py) in the exam. The machine only writes the parts; scores and sheets are made on the Mac from the unpacked archives.

    items [--rehearse]     # machine, after coco and flickr: the drafts -> output/witness/chain/items.json
    score [--rehearse]     # Mac -> results/lcr_exam_witness[_rehearsal].json; an existing result is never replaced
    make | read [--rehearse]     # Mac: blind rounds on Flickr8k (ours, GIT), COCO, and a fault count on a simple random part of all Flickr8k pictures
Rows: B0 the draft; LCR the system with the taught eyes; T the plain chain on the draft; T@plain, T@no_look, T@elsewhere, T@rewrite its controls (witness_system.rows); direct the witness's own caption (context, no system)."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(ROOT / "explore/combined"), str(ROOT / "scripts"), str(ROOT)]
import exam as X  # noqa: E402
import exam_judge as E  # noqa: E402
import final_read as F  # noqa: E402
import judge_distinct as J  # noqa: E402
import witness_system as WS  # noqa: E402
from lcr import cache, claims, config  # noqa: E402

SPLITS = {False: X.TEST, True: X.DEV}; FLICKR = {False: ["test", "test-git"], True: ["validation", "validation-git"]}; ARMS, FAULTS = ("B0", "LCR", "T", "rewrite"), 250
PAIRS = (("T", "B0"), ("T", "LCR"), ("T", "rewrite"), ("LCR", "B0"))
PRIMARY = "U(T) - U(T@plain) > 0: 97.5% bootstrap interval over the 5,000 COCO test images"
result = lambda r, what="": config.RESULTS / f"lcr_exam_witness{what}{'_rehearsal' if r else ''}.json"
norm = lambda t: " ".join(claims.words(t))


def items(r):
    D = {s: {q["id"]: norm(q["draft"]) for q in cache.load_json(X.P / f"A_{s}_lcr4.json")} for s in SPLITS[r] + FLICKR[r]}; WS.OUT.mkdir(parents=True, exist_ok=True); cache.save_json(D, WS.OUT / "items.json"); print({s: len(c) for s, c in D.items()})


def source(r):
    """Every stored part is read from the archives of one run."""
    E.source(r); X.P = E.R.Y.P; WS.OUT = config.CACHE.parents[1] / "output/witness/chain"


def collect(stems):
    S, D = {}, WS.merged("direct")
    for s in stems:
        for n, c in WS.rows(s).items():
            S.setdefault({"draft": "B0", "chain": "T"}.get(n, f"T@{n}"), {}).update(c)
        S.setdefault("LCR", {}).update({i: norm(t) for i, t in E.R.rows(s)["system"].items()})
    S["direct"] = {i: norm(D[i]) for i in S["B0"]}; assert all(set(c) == set(S["B0"]) for c in S.values()); return S


def place(stems):
    """Look's place against another place: which of two different rewrites of the same half sentence does the witness believe? Every picture once."""
    V, B, D, n = WS.merged("write"), WS.merged("believe"), WS.load(WS.OUT / "items.json"), {}
    for s in stems:
        for i, t in D[s].items():
            e = V.get(f"{i}|{t}", dict(edits={}))["edits"]
            if e.get("re_look") and e["re_else"] and e["re_look"] != e["re_else"]:
                n[i] = tuple(q != t and B[f"{i}|{q}"] < 0 for q in (e["re_look"], e["re_else"]))
    from math import comb
    a, b = sum(x and not y for x, y in n.values()), sum(y and not x for x, y in n.values()); p = min(1., 2 * sum(comb(a + b, k) for k in range(max(a, b), a + b + 1)) / 2 ** (a + b)); return dict(pictures=len(n), look=sum(x for x, _ in n.values()), elsewhere=sum(y for _, y in n.values()), only_look=a, only_elsewhere=b, p_two_sided=p)


def score(r):
    from compare import utility
    from lcr import chair, coco, data, metrics
    if result(r).exists():
        raise SystemExit(f"{result(r)} exists: the test is read once")
    S = collect(SPLITS[r]); R = dict(primary=PRIMARY, coco=X.coco_scores(S), place=place(SPLITS[r] + FLICKR[r][:1])); caps = {"coco": S}
    metric, M = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), {i: coco.row(i) for i in S["B0"]}; ev = X.runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair")["score_captions"]; u = {a: utility(ev(S[a], S["B0"], M, metric)) for a in ("T", "T@plain", "T@no_look", "T@elsewhere")}; N = len(M); W = np.random.default_rng(415).multinomial(N, np.full(N, 1 / N), 5000) / N
    for a in ("T@plain", "T@no_look", "T@elsewhere"):
        d = u["T"] - u[a]; R[f"U: T - {a}"] = dict(value=round(float(d.mean()), 3), ci95=np.quantile(W @ d, [.025, .975]).round(3).tolist(), ci975=np.quantile(W @ d, [.0125, .9875]).round(3).tolist())
    R["primary_holds"] = R["U: T - T@plain"]["ci975"][0] > 0
    for s in FLICKR[r]:
        S = caps[s] = collect([s]); ref = {i: data.references(i) for i in S["B0"]}; R[s] = {a: {k: float(v) for k, v in metrics.caption_scores(c, ref).items()} | dict(changed=sum(c[i] != S["B0"][i] for i in c)) for a, c in S.items()}
    cache.save_json(caps, X.P / "lcr_exam_witness_captions.json"); cache.save_json(R, result(r)); print("PRIMARY", PRIMARY, "|", R["U: T - T@plain"], "holds:", R["primary_holds"]); print("LOOK", R["place"], R["U: T - T@no_look"], R["U: T - T@elsewhere"])
    [print(a, {k: q[k] for k in ("U", "CHAIR_i", "CIDEr", "changed", "removed", "added", "LCR_U_minus_this")}) for a, q in R["coco"].items()]; [print(s, {a: round(q["CIDEr"], 4) for a, q in R[s].items()}) for s in FLICKR[r]]


def rounds(r):
    n = "rehearse" if r else "test"; return {f"final_chain_{n}_ours": FLICKR[r][:1], f"final_chain_{n}_git": FLICKR[r][1:], f"final_chain_{n}_coco": SPLITS[r], f"all_chain_{n}_faults": FLICKR[r][:1]}


def texts(tag, stems):
    T = {}
    for s in stems:
        S = collect([s]); S["rewrite"] = S["T@rewrite"]; T |= {f"{s}|{i}": {a: S[a][i] for a in ARMS} for i in S["B0"]}
    return T, E.sample(T, FAULTS) if tag.startswith("all_") else E.sample({k: v for k, v in T.items() if len(set(v.values())) > 1})


def make(r):
    import named
    if there := [t for t in rounds(r) if (ROOT / "output/judge" / t).exists()]:
        raise SystemExit(f"already made: {there}; move the folders away first")
    fetch, share = named.fetch, {}; named.fetch = lambda ids: fetch(E.from_coco(ids))
    for tag, stems in rounds(r).items():
        T, Q = texts(tag, stems); share[tag] = {f"{a} vs {b}": sum(t[a] != t[b] for t in T.values()) / len(T) for a, b in PAIRS}; p = WS.OUT / f"judge_{tag}.json"; cache.save_json(Q, p); J.make(tag, str(p), *ARMS); o = ROOT / "output/judge" / tag; v = o.with_name(f"{tag}_view"); shutil.copytree(o / "sheets", v / "sheets"); f = tag.startswith("all_"); m = len(cache.load_json(o / "key.json")["items"]); (v / "JUDGE.md").write_text((HERE / ("FAULTS.md" if f else "JUDGE.md")).read_text().rstrip() + "\n\n" + E.RULES + (E.FAULT_RULES if f else E.SCORE_RULES).replace("LAST", str(m))); print("judge:", v, m, "images", {k: round(x, 3) for k, x in share[tag].items()})
    cache.save_json(share, WS.OUT / "judge_shares.json")


def faults(K, L):
    v = {a: np.array([any(L[str(n + 1)][k["letters"][a]][f] > 0 for f in E.KINDS) for n, k in enumerate(K)], float) for a in ARMS}; n = len(K); W = np.random.default_rng(415).multinomial(n, np.full(n, 1 / n), 5000) / n; band = lambda x: [round(100 * float(x.mean()), 1), *(100 * np.quantile(W @ x, [.025, .975])).round(1).tolist()]
    return dict(captions=n, faulty_percent={a: band(x) for a, x in v.items()}, T_minus_B0=band(v["T"] - v["B0"]), T_minus_LCR=band(v["T"] - v["LCR"]), T_minus_rewrite=band(v["T"] - v["rewrite"]), LCR_minus_B0=band(v["LCR"] - v["B0"]), kinds={a: {f: sum(L[str(m + 1)][k["letters"][a]][f] > 0 for m, k in enumerate(K)) for f in E.KINDS} for a in ARMS})


def read(r):
    O, P, Q = {}, list(PAIRS), {}
    for tag in rounds(r):
        E.collect_labels(tag)
        if tag.startswith("final_"):
            Q[tag] = F.rows(tag[6:]); O[tag] = F.read(Q[tag], P)
        else:
            d = ROOT / "output/judge" / tag; K, L = cache.load_json(d / "key.json")["items"], json.loads((d / "labels.json").read_text()); assert all(set(L[str(n + 1)]) == set(k["printed"]) for n, k in enumerate(K)); O[tag] = faults(K, L)
    O["Flickr8k together"] = F.read([x for t, q in Q.items() if not t.endswith("coco") for x in q], P); [print(n, *(f"\n   {k} {v}" for k, v in o.items())) for n, o in O.items()]; cache.save_json(dict(judge="Claude, one fresh agent per round, blind (an AI judge)", shares=cache.load_json(WS.OUT / "judge_shares.json"), rounds=O), result(r, "_judge"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("step", choices=("items", "score", "make", "read")); p.add_argument("--rehearse", action="store_true"); a = p.parse_args()
    from lcr import coco
    coco.register()
    if not a.rehearse:
        config.require_frozen(*SPLITS[False], "test"); X.check_frozen()
    if a.step != "items":
        source(a.rehearse)
    globals()[a.step](a.rehearse)
