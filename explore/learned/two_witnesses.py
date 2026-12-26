"""Look names the thing, the captioner must have said it itself (protocol, "iki tanık"). CPU -> two_witnesses.json

    python explore/learned/two_witnesses.py fit | dev | git
"""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(HERE.parent / "evidence"), str(ROOT), str(ROOT / "scripts")]
import retell as R  # noqa: E402
import threshold as TH  # noqa: E402
from human_gate import coco_object  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

law, N, C, D = TH.law, TH.N, TH.C, config.CACHE / "learned"


def agree(texts, B, word, name, said, lp):
    free = [t for t in texts if name in said(t) and word not in said(t) and all(B.get(o, 1.) >= .5 for o in said(t))]; return max(free, key=lambda t: lp.get(t, -9.)) if name and name != word and free else None


def main(split):
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = runpy.run_path(str(ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair"); gate = cache.load_json(ROOT / "explore/combined/gate_clean.json"); src, part = ("git", "dev") if split == "git" else ("beam", split); V = cache.load_json(D / "veto.json") if (D / "veto.json").exists() else {}
    T, p, rows = N.gated("fit", metric) if part == "fit" else law.doubts(src, metric, gate); y = np.array([t["right"] for t in T]); drafts = {i: C.words(r["draft"]) for i, r in rows.items()}; X = cache.load_json(N.OUT / "named_texts.json"); W = np.load(D / "draws_scalars.npz"); lp, B, seen = {}, {}, {}; said = lambda t: seen.setdefault(t, frozenset(metric.mentions(t)))
    for s in law.shards(part):
        lp |= {i: {C.words(t): v for t, v in q.items()} for i, q in cache.load_json(D / f"draws_{s}.json").items()}; cl = {}
        for (i, _, c, o), v in zip(W[f"{s}|key"], W[f"{s}|scalars"]):
            m = V.get(i, {}).get(c, v[0]); m is None or cl.setdefault(i, []).append((o, R.logit(R.trust.p_supported(gate, [m, v[1]]))))
        B |= {i: R.beliefs(q) for i, q in cl.items()}
    texts = {}
    for n in law.L.names("git" if src == "git" else part):
        for f, g in ((N.E / "zoom/out" / f"zoom_{n}.json", lambda v: v["text"]), (N.HERE / "out" / f"zoomed_{n}.json", lambda v: v)):
            for i, q in (cache.load_json(f) if f.exists() else {}).items():
                for c, v in q.items():
                    texts.setdefault((i, c), {}).update({k: t for k, t in g(v).items() if t})
    res = {}
    for gname, q in (("real", np.asarray(p)), ("perfect", np.where(y, 1., np.asarray(p) / 2))):
        todo = {i: j for i, j in C.worst(T, q).items() if f"{split}|{i}|{T[j]['cls']}" in X}; keep = [i for i in todo if i in lp]; caps = {k: {} for k in ("cascade", "two witnesses", "control")}; used = {k: 0 for k in caps}
        for i in keep:
            c = T[todo[i]]["cls"]; word = coco_object(drafts[i], dict(cls=c), metric); ok = [t for t in sorted(lp[i]) if t != drafts[i] and not C.broken(t, drafts[i])]; t = dict(texts.get((i, c), {}), re_look=X[f"{split}|{i}|{c}"].get("re_look"), retell=R.consistent(ok, B.get(i, {}) | {word: 0.}, drafts[i], said, lp[i])); base = C.words(C.cascade(drafts[i], c, t, law.STEPS)); caps["cascade"][i] = base
            for k, tag in (("two witnesses", "named_as"), ("control", "named_ctrl_as")):
                a = agree(ok, B.get(i, {}), word, X[f"{split}|{i}|{c}"].get(tag), said, lp[i]); used[k] += a is not None; caps[k][i] = a or base
                if gname == "real" and k == "two witnesses" and a and a != base:
                    print("   ", "R" if y[todo[i]] else "W", word, "->", X[f"{split}|{i}|{c}"][tag], "|", drafts[i], "=>", a, "(today:", base + ")")
        U = {k: C.utility(ev["score_captions"](v, {i: drafts[i] for i in keep}, {i: coco.row(i) for i in keep}, metric)) / len(drafts) for k, v in caps.items()}; w = np.random.default_rng(415).multinomial(len(keep), np.full(len(keep), 1 / len(keep)), 4000)
        res[gname] = dict(doubted=len(keep), without_draws=len(todo) - len(keep), used=used, U={k: round(float(u.sum()), 2) for k, u in U.items()}, **{f"two witnesses - {k}": [round(float((U["two witnesses"] - U[k]).sum()), 2), *np.quantile(w @ (U["two witnesses"] - U[k]), [.025, .975]).round(2).tolist()] for k in ("cascade", "control")}); print(split, gname, res[gname])
    dst = HERE / "two_witnesses.json"; old = cache.load_json(dst) if dst.exists() else {}; cache.save_json(old | {split: res}, dst)


if __name__ == "__main__":
    main(sys.argv[1])
