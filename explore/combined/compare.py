"""One gate, every executor, human object labels on cocofit (docs/RETELL_S4_PROTOKOL.md, "Birleşimde CEM"). CPU.

    python explore/combined/compare.py            # -> explore/combined/report.json
Gate: out-of-fold P(word is right) of final_gate.py.
Each image gets at most one edit: its most doubted claim, if P < 0.5. Every executor edits the SAME claims; if the doubted word is
still in its text, the phrase is cut, and if no safe cut exists the draft stays. `*_ctrl`, `cem_none`: the matched controls.
"""
import json
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; E = HERE.parent
sys.path[:0] = [str(E / "second_look"), str(E / "evidence"), str(HERE.parents[1]), str(HERE.parents[1] / "scripts")]
import analyse as second  # noqa: E402
from lcr import cache, chair, claims, coco, config  # noqa: E402
from lcr.vocab import CLASSES  # noqa: E402

P = config.CACHE / "pipeline"
EXECUTORS = {"cut": "cut", "in_look": "in_look", "re_look": "re_look", "cem": "cem", "cem_prefix": "cem_prefix", "cemplus": "cemplus", "cemplus_prefix": "cemplus_prefix", "plus_look": "plus_look", "LCR2": "re_look"}
CONTROLS = {"in_ctrl": "in_ctrl", "in_det": "in_det", "re_ctrl": "re_ctrl", "cem_none": "cem_none", "cemplus_none": "cemplus_none", "plus_ctrl": "plus_ctrl", "plus_det": "plus_det", "LCR2_ctrl": "re_ctrl", "plus_guard": "plus_look", "protect": "plus_look"}
PAIRS = [("in_look", "cut"), ("cem", "cut"), ("cemplus", "cut"), ("cemplus", "cem"), ("cemplus", "cemplus_none"), ("cemplus_prefix", "cemplus"), ("cemplus_prefix", "cut"), ("cemplus_prefix", "in_look"), ("cemplus_prefix", "re_look"), ("protect", "plus_guard"), ("LCR2", "plus_look"), ("LCR2", "re_look"), ("LCR2", "cut"), ("LCR2", "LCR2_ctrl"), ("LCR2", "plus_guard"), ("plus_look", "cut"), ("plus_look", "cemplus_prefix"), ("plus_look", "re_look"), ("plus_look", "plus_ctrl"), ("plus_look", "plus_det"), ("re_look", "cut"), ("in_look", "in_ctrl"), ("re_look", "re_ctrl"), ("cem", "cem_none"), ("in_look", "cem")]
words = lambda t: " ".join(claims.words(t))


def apply(draft, cls, text, cut):
    """The executor's text if the doubted word has left it, else the cut, else the draft letter for letter."""
    for t in (text, cut):
        if t and words(t) != words(draft) and cls not in {c.cls for c in claims.extract(t)}:
            return words(t)
    return draft


FUNCTION = set("a an the of in on at with to and is are his her its their while by from for up down next front".split())


def broken(text, draft):
    """Degenerate output, from the text alone: a content word three times (and more often than in the draft), a repeated
    trigram, or less than half of the draft left."""
    w, d = claims.words(text), claims.words(draft); tri = list(zip(w, w[1:], w[2:]))
    return (any(w.count(x) >= 3 and w.count(x) > d.count(x) for x in set(w) - FUNCTION) or len(set(tri)) < len(tri) and len(set(zip(d, d[1:], d[2:]))) == max(len(d) - 2, 0)
            or len(w) < max(3, len(d) / 2))


def cascade(draft, cls, t, steps=("re_look", "plus_look", "cut")):
    """LCR2: the least forceful step whose sentence has dropped the doubted word and is not degenerate; else the draft."""
    for key in steps:
        x = t.get(key)
        if x and words(x) != words(draft) and cls not in {c.cls for c in claims.extract(x)} and not broken(x, draft):
            return words(x)
    return draft


def veto(draft, cls, t, key="re_look"):
    """The rewrite is a second vote: if it names the doubted object again, the draft stays. The cut only replaces broken text."""
    x = t.get(key)
    if x and not broken(x, draft) and cls in {c.cls for c in claims.extract(x)}:
        return draft
    return cascade(draft, cls, t, (key, "cut"))


def protect(draft, cls, t, trusted):
    """LCR+koru: prefer the cut when the rewrite drops another object the gate trusts and the cut keeps them all."""
    has = lambda x: {c.cls for c in claims.extract(x)}
    new, cut = cascade(draft, cls, t, ("plus_look", "cut")), cascade(draft, cls, t, ("cut",))
    return cut if words(cut) != words(draft) and trusted - has(new) and not trusted - has(cut) else new


def worst(T, p):
    """{image: index of its most doubted claim}, only where P < 0.5."""
    out = {}
    for j in np.flatnonzero(p < .5):
        i = T[j]["id"]
        if i not in out or p[j] < p[out[i]]:
            out[i] = j
    return out


def utility(m):
    return 100 * ((m[:, 7] - m[:, 8]) - (m[:, 9] - m[:, 10]))


def main(shards=(0, 1, 2)):
    coco.register()
    ev = runpy.run_path(str(config.ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair")
    metric, T, drafts, texts = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), [], {}, {}
    look = json.loads((HERE / "gate.json").read_text())["name"]
    for k in shards:
        s, sp = P / f"A_cocofit{k}_lcr4", f"cocofit{k}"
        rows = cache.load_json(Path(f"{s}.json")); drafts.update({r["id"]: r["draft"] for r in rows})
        big = Path(f"{s}_large.npz")
        T += second.table(rows, cache.load_json(Path(f"{s}_capsig.json")), {i: v["sample"] for i, v in cache.load_json(Path(f"{s}_cons.json")).items()},
                          coco.row, metric, dict(np.load(f"{s}_second.npz")), dict(np.load(big)) if big.exists() else None, CLASSES)
        for i, q in cache.load_json(E / "zoom" / "out" / f"zoom_{sp}.json").items():
            for c, v in q.items():
                texts[i, c] = dict(v["text"])
        for name, tag in (("ours_cem_lcr4", "cem"), ("ours_cemplus_lcr4", "cemplus")):
            f = E / "cem" / "out" / f"{name}_{sp}.json"
            for i, q in (cache.load_json(f) if f.exists() else {}).items():
                for c, v in q.items():
                    texts.setdefault((i, c), {}).update({tag: v["cem"]} | ({f"{tag}_prefix": v["cem_prefix"]} if "cem_prefix" in v else {}) | {f"{tag}_none": v["cem_none"]})
        f = HERE / "out" / f"zoomed_{sp}.json"
        for i, q in (cache.load_json(f) if f.exists() else {}).items():
            for c, v in q.items():
                texts.setdefault((i, c), {}).update(v)
    F = {k: np.array([t[k] for t in T]) for k in T[0]}
    ids, img = np.unique(F["id"], return_inverse=True)
    oof = {(x["id"], x["cls"]): x["p"] for x in json.loads((HERE / "oof.json").read_text())}      # final_gate.py, image folds
    p = np.array([oof[t["id"], t["cls"]] for t in T])
    trusted = {}
    for t, q in zip(T, p):
        if q >= .5:
            trusted.setdefault(t["id"], set()).add(t["cls"])
    todo = worst(T, p); names = {**EXECUTORS, **CONTROLS}
    names = {n: key for n, key in names.items() if any(key in texts.get((T[j]["id"], T[j]["cls"]), {}) for j in todo.values())}
    manifest, per, caps = {i: coco.row(i) for i in drafts}, {}, {}
    for n, key in {"draft": None, **names}.items():
        caps[n] = dict(drafts)
        for i, j in todo.items() if key else ():
            t = texts.get((i, T[j]["cls"]), {})
            steps = dict(LCR2=("re_look", "plus_look", "cut"), LCR2_ctrl=("re_ctrl", "plus_ctrl", "cut"), plus_guard=("plus_look", "cut")).get(n)
            caps[n][i] = cascade(drafts[i], T[j]["cls"], t, steps) if steps else protect(drafts[i], T[j]["cls"], t, trusted.get(i, set()) - {T[j]["cls"]}) if n == "protect" else apply(drafts[i], T[j]["cls"], t.get(key), t.get("cut"))
        per[n] = ev["score_captions"](caps[n], drafts, manifest, metric)
    N = len(drafts); w = np.random.default_rng(415).multinomial(N, np.full(N, 1 / N), size=2000) / N
    ci = lambda x: [float(v) for v in np.quantile(w @ x, [.025, .975])]
    y = F["right"].astype(bool); hit = [j for j in todo.values() if not y[j]]
    out = dict(images=N, claims=len(T), wrong=int((~y).sum()), gate=look, doubted=len(todo), doubted_wrong=len(hit), systems={}, differences={})
    print(f"{N} images, {len(T)} claims, {out['wrong']} wrong; gate doubts {len(todo)}, {len(hit)} of them wrong; gate: {look}")
    for n, m in per.items():
        u = utility(m); s = m.sum(0)
        out["systems"][n] = dict(U=float(u.mean()), ci95=ci(u), changed=int(s[6]), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])],
                                 CIDEr=float(m[:, 0].mean()), CHAIR_i=float(100 * s[2] / s[1]))
        print(f"{n:9s} U {u.mean():+.2f} [{ci(u)[0]:+.2f}, {ci(u)[1]:+.2f}] changed {int(s[6])} removed {int(s[7])}h/{int(s[8])}r added {int(s[9])}h/{int(s[10])}r CIDEr {m[:, 0].mean():.4f} CHAIR_i {100 * s[2] / s[1]:.2f}")
    for a, b in PAIRS:
        if a in per and b in per:
            d = utility(per[a]) - utility(per[b]); out["differences"][f"{a} - {b}"] = [float(d.mean()), *ci(d)]
            print(f"{a} - {b}: {d.mean():+.2f} [{ci(d)[0]:+.2f}, {ci(d)[1]:+.2f}]")
    best = max((n for n in EXECUTORS if n in per), key=lambda n: out["systems"][n]["U"]); out["best"] = best
    print("largest U:", best)
    for n in per:
        print(f"{n:14s} degenerate outputs {sum(broken(caps[n][i], drafts[i]) for i in todo if caps[n][i] != drafts[i])}", end=" | ")
    print()
    cache.save_json(out, HERE / "report.json")
    cache.save_json([dict(id=i, cls=T[j]["cls"], p=float(p[j]), wrong=bool(~y[j]), draft=drafts[i], **{n: caps[n][i] for n in names}) for i, j in todo.items()], HERE / "edits.json")


if __name__ == "__main__":
    main()
