"""Rows of eye_system.py on data that may be read: U, CHAIR_i, CIDEr and broken words, and the difference of the system to every other row. CPU.

    python explore/learned/sys_rows.py fit | dev      # -> sys_rows.json; also explore/combined/out/sys_texts_<split>.json for the blind judge (old = the system before this one, eye_<stem>.json)
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import eye_law as L  # noqa: E402
import eye_system as Y  # noqa: E402
import spelling  # noqa: E402
from lcr import cache, chair, coco  # noqa: E402


def main(split):
    metric, ev, words, R, D, texts = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), L.ev(), spelling.lexicon(), {}, {}, {}
    for src in L.SOURCES:
        stems = [s + L.TAIL[src] for s in L.SHARDS[split] if (L.OUT / f"sys_{s}{L.TAIL[src]}.json").exists()]
        if not stems:
            continue
        rows = {}
        for s in stems:
            for a, c in Y.captions(s).items():
                rows.setdefault(a, {}).update(c)
            raw = {r["id"]: r["draft"] for r in cache.load_json(Y.P / f"A_{s}_lcr4.json")}; rows.setdefault("draft", {}).update(raw); rows.setdefault("old", {}).update(raw | {i: v["text"]["loop"] for i, v in cache.load_json(L.OUT / f"eye_{s}.json")["doubted"].items() if v["text"]["loop"] != L.C.words(raw[i])})
        drafts = rows["draft"]; man = {i: coco.row(i) for i in drafts}; U = {}
        for a, c in rows.items():
            m = ev(c, drafts, man, metric); s = m.sum(0); U[a] = L.C.utility(m); R[f"{src}|{a}"] = dict(U=round(float(U[a].mean()), 2), changed=int(s[6]), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])], CHAIR_i=round(float(100 * s[2] / s[1]), 2), recall=round(float(100 * s[5] / s[4]), 2), CIDEr=round(float(m[:, 0].mean()), 4), broken=sum(spelling.broken(t, words) is not None for t in c.values())); print(src, a, R[f"{src}|{a}"])
        for a in U:
            for i, x in zip(drafts, U["system"] - U[a]):
                D.setdefault(a, {}).setdefault(i, []).append(x)
        n = L.C.words; texts |= {f"{src}|{i}": {a: n(rows[a][i]) for a in ("draft", "old", "words", "system")} for i in drafts if n(rows["system"][i]) != n(rows["old"][i])}
    for a, d in D.items():
        v = np.array([np.mean(x) for x in d.values()]); b = np.random.default_rng(415).integers(0, len(v), (3000, len(v))); R[f"system - {a}"] = [round(float(v.mean()), 3), *np.quantile(v[b].mean(1), [.025, .975]).round(3).tolist()]; print("system -", a, R[f"system - {a}"])
    dst = HERE / "sys_rows.json"; cache.save_json((cache.load_json(dst) if dst.exists() else {}) | {split: R}, dst); cache.save_json(texts, L.OUT / f"sys_texts_{split}.json"); print(len(texts), "captions differ from the old system")


if __name__ == "__main__":
    coco.register(); main(sys.argv[1])
