"""The off-list stream with the new last step (protocol, "Kapsamı yeni düzelticiyle yeniden açmak").

    python explore/combined/offlist_retell.py write      # 50 captions of each doubted image; small, runs on the Mac
    python explore/combined/offlist_retell.py score      # -> offlist_retell.json and texts for the blind judge
"""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import offlist_gate as O  # noqa: E402
import retell as R  # noqa: E402
from lcr import cache, coco, config  # noqa: E402

C, OUT = O.C, HERE / "out" / "retell_offlist.json"


def write():
    import named as N
    D, _ = O.doubts(); jobs, own, shares = [], {}, {}; clean = cache.load_json(HERE / "gate_clean.json")
    for split, (T, todo, drafts) in D.items():
        jobs += [(f"{split}|{i}|{T[j]['obj']}", i, drafts[i], None, T[j]["obj"]) for i, j in todo.items()]
    for s in ("cocofit0", "cocofit1", "cocofit2", "cocodev0", "cocodev1"):
        own |= {r["id"]: r["draft"] for r in cache.load_json(O.P / f"A_{s}_lcr4.json")}; f = O.P / f"A_{s}_lcr4_cons100.json"
        shares |= {i: {c: sum(map(int, h[:50])) / 50 for c, h in v["hits"].items()} for i, v in cache.load_json(f).items()} if f.exists() else {i: v["sample"] for i, v in cache.load_json(N.DRAWS50 / f"A_{s}_lcr4_cons.json").items()}
    N.fetch(sorted({j[1] for j in jobs})); print(len(jobs), "doubted"); R.write(jobs, own, shares, clean, OUT)


def score():
    D, metric = O.doubts(); X = cache.load_json(OUT); ev = runpy.run_path(str(config.ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair"); res, texts = {}, {}
    for split, (T, todo, drafts) in D.items():
        base = {i: C.words(d) for i, d in drafts.items()}; two = base | {i: O.edit(drafts[i], T[j]["obj"], T[j], metric) for i, j in todo.items()}; two = {i: C.words(t) for i, t in two.items()}
        three = base | {i: two[i] if two[i] != base[i] else X[f"{split}|{i}|{T[j]['obj']}"]["retell"] or base[i] for i, j in todo.items()}
        for name, cap in (("two steps", two), ("with retelling", three)):
            m = ev["score_captions"](cap, base, {i: coco.row(i) for i in base}, metric); u = C.utility(m); s = m.sum(0); n = len(u); w = np.random.default_rng(415).multinomial(n, np.full(n, 1 / n), 2000) / n
            res[f"{split}/{name}"] = r = dict(U=float(u.mean()), ci95=np.quantile(w @ u, [.025, .975]).round(3).tolist(), doubted=len(todo), wrong=int(sum(not T[j]["right"] for j in todo.values())), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])]); print(split, name, r)
        for i, j in todo.items():
            print("  ", "R" if T[j]["right"] else "W", T[j]["obj"], "|", base[i], "=>", three[i] if three[i] != base[i] else "(same)"); texts[f"{split}|{i}"] = dict(draft=base[i], primary=two[i], cascade=three[i], retold=three[i])
    rest = (res["dev/with retelling"]["U"] + res["git/with retelling"]["U"]) / 2; res["numbers pass"] = res["fit/with retelling"]["U"] >= .0999 and rest >= 0; print("dev+git", round(rest, 3), "passes:", res["numbers pass"]); cache.save_json(res, HERE / "offlist_retell.json"); cache.save_json(texts, HERE / "offlist_retell_texts.json")


if __name__ == "__main__":
    dict(write=write, score=score)[sys.argv[1]]()
