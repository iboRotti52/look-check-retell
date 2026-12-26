"""The gates of NOT.md on the texts of rt.py. CPU, no model.

    LCR_DEVICE=cpu .venv/bin/python explore/flickr/retell/exam_rt.py [two|cemplus]      # -> exam_<name>.json, tmp/judge_<name>_{first,strict}.json for the blind judge
Rows of cocodev: LCR (present system), <arm>_first (the arm's text if the second Check accepts it, else the present order), <arm>_strict (else the draft): the fair pair is trained_strict against frozen_strict.
"""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/learned"), str(ROOT / "explore/combined"), str(ROOT), str(ROOT / "scripts")]
import eye_system as Y  # noqa: E402
import lcr_rows as L  # noqa: E402
from lcr import cache, chair, coco  # noqa: E402

HOME, REH = (Y.OUT, Y.P), (ROOT / "output/reh_exam/explore/combined/out", ROOT / "output/reh_exam/data/cache/pipeline"); SOURCES = dict(beam=("cocodev0", "cocodev1"), git=("cocodev0-git", "cocodev1-git"), validation=("validation",), validation_git=("validation-git",)); K = 4000


def load(name, stem):
    """({row: {image: caption}}, drafts, doubts with the new texts)"""
    Y.OUT, Y.P = REH if stem.startswith("validation") else HOME; T = cache.load_json(HERE / f"out/{name}_{stem}.json"); D = cache.load_json(Y.OUT / f"sys_{stem}.json"); V = cache.load_json(Y.OUT / f"verb_{stem}.json"); raw = {r["id"]: r["draft"] for r in cache.load_json(Y.P / f"A_{stem}_lcr4.json")}; now = Y.captions(stem)["system"]; R = dict(LCR=now); C = Y.C
    for a in sorted({a for v in T.values() for a in v["passes"]}):
        R[f"{a}_first"], R[f"{a}_strict"] = dict(now), dict(now)
        for i, v in D["doubted"].items():
            ok = i in T and T[i]["passes"][a]; home = C.words(D["spelt"][i]) if i in D["spelt"] else raw[i]; R[f"{a}_strict"][i] = T[i]["text"][a] if ok else home
            if ok:
                R[f"{a}_first"][i] = T[i]["text"][a]
    return {n: L.actions(c, V) for n, c in R.items()}, raw, {i: dict(T.get(i, {}), all=v) for i, v in D["doubted"].items()}


def main(name):
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair")["score_captions"]; C, R, every, judge = Y.C, {}, [], dict(first={}, strict={}); rng = np.random.default_rng(415)
    band = lambda x, w: [round(float(x.mean()), 4), *np.quantile((w @ x) / np.maximum(w.sum(1), 1), [.025, .975]).round(4).tolist()]
    for src, stems in SOURCES.items():
        if not all((HERE / f"out/{name}_{s}.json").exists() for s in stems):
            print("no texts for", src); continue
        S, raw, D = {}, {}, {}
        for s in stems:
            r, d, q = load(name, s); raw |= d; D |= {(s, i): v for i, v in q.items()}; [S.setdefault(n, {}).update(c) for n, c in r.items()]
        every += [(i, v) for (_, i), v in D.items()]; arms = sorted(n[:-6] for n in S if n.endswith("_first")); r = dict(doubted=len(D), with_text=sum("passes" in v for v in D.values()), accepted={a: sum(v.get("passes", {}).get(a, False) for v in D.values()) for a in arms})
        changed = [i for _, i in D if C.words(S["LCR"][i]) != C.words(raw[i])]; long = lambda n: float(np.mean([len(S[n][i].split()) for i in changed])); r["words_in_changed_captions"] = {n: round(long(n), 2) for n in S if n == "LCR" or n.endswith("_first")}; r["own_text_share"] = {a: round(sum(v.get("passes", {}).get(a, False) for v in D.values()) / max(1, sum(C.words(S[f"{a}_first"][i]) != C.words(raw[i]) for _, i in D)), 3) for a in arms}
        if src in ("beam", "git"):
            M = {i: coco.row(i) for i in raw}; m = {n: ev(c, raw, M, metric) for n, c in dict(B0=raw, **S).items()}; w = rng.multinomial(len(raw), np.full(len(raw), 1 / len(raw)), K).astype(float); rate = lambda x: 100 * (w @ x[:, 2]) / (w @ x[:, 1])
            for n, x in m.items():
                q = x.sum(0); r[n] = dict(U=band(C.utility(x), w), CHAIR_i=round(float(100 * q[2] / q[1]), 3), CIDEr=round(float(x[:, 0].mean()), 4), removed=[int(q[7]), int(q[8])], added=[int(q[9]), int(q[10])])
            pair = lambda a, b: dict(U=band(C.utility(m[a]) - C.utility(m[b]), w), CIDEr=band(m[a][:, 0] - m[b][:, 0], w), CHAIR_i=[round(r[a]["CHAIR_i"] - r[b]["CHAIR_i"], 3), *np.quantile(rate(m[a]) - rate(m[b]), [.025, .975]).round(3).tolist()]); r["differences"] = {f"{a} - {b}": pair(a, b) for a, b in (("trained_first", "LCR"), ("trained_strict", "frozen_strict"), ("trained_many_first", "LCR"), ("trained_many_strict", "frozen_many_strict"), ("trained_strict", "none_strict"), ("trained_strict", "elsewhere_strict")) if a in m and b in m}
        n = C.words; pool = {"first": ("B0", "LCR", "trained"), "strict": ("B0", "frozen", "trained")}
        for i in raw:
            a = dict(B0=n(raw[i]), LCR=n(S["LCR"][i]), trained=n(S["trained_first"][i])); judge["first"].update({f"{src}|{i}": a} if a["LCR"] != a["trained"] else {})
            if "frozen_strict" in S:
                b = dict(B0=n(raw[i]), frozen=n(S["frozen_strict"][i]), trained=n(S["trained_strict"][i])); judge["strict"].update({f"{src}|{i}": b} if b["frozen"] != b["trained"] else {})
        R[src] = r; print(src); [print("  ", k, v) for k, v in r.items()]
    T = [(i, v["passes"]) for i, v in every if "passes" in v]; u, g = np.unique([i for i, _ in T], return_inverse=True); w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), K)[:, g].astype(float); f = lambda a: np.array([p[a] for _, p in T], float); R["first_pass"] = {a: band(f(a), w) for a in T[0][1]} | {f"trained - {b}": band(f("trained") - f(b), w) for b in ("frozen", "none", "turned", "elsewhere") if b in T[0][1]}; [print(k, v) for k, v in R["first_pass"].items()]
    (HERE / "tmp").mkdir(exist_ok=True)
    for k, J in judge.items():
        keep = sorted(J) if len(J) <= 160 else sorted(rng.permutation(sorted(J))[:160].tolist()); J and cache.save_json({i: J[i] for i in keep}, HERE / f"tmp/judge_{name}_{k}.json"); print("for the judge,", k, len(keep), "of", len(J))
    cache.save_json(R, HERE / f"exam_{name}.json")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "two")
