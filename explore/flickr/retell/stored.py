"""What the stored files say: CEM+'s stored candidate first in the present system. CPU, no model.

    LCR_DEVICE=cpu .venv/bin/python explore/flickr/retell/stored.py      # -> stored.json
"""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/learned"), str(ROOT / "explore/combined"), str(ROOT), str(ROOT / "scripts")]
import eye_system as Y  # noqa: E402
import lcr_rows as L  # noqa: E402
import seeing_edits as E  # noqa: E402
import spelling  # noqa: E402
from human_gate import coco_object  # noqa: E402
from lcr import cache, chair, coco  # noqa: E402

STEMS = dict(beam=("cocodev0", "cocodev1"), git=("cocodev0-git", "cocodev1-git"), fit=("cocofit0", "cocofit1", "cocofit2"))


def main():
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); B, words, C = E.belief(), spelling.lexicon(), Y.C; memo = {}; said = lambda t: memo.setdefault(t, frozenset(set(metric.mentions(t)) - {"orange"})); real = lambda t: spelling.broken(t, words) is None; ev = runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair")["score_captions"]; R, texts = {}, {}
    for src, stems in STEMS.items():
        base, S, n = {}, {}, dict(doubted=0, reach=0, passed_trained=0, passed_frozen=0, kept_word_trained=0, kept_word_frozen=0, taken_trained=0, taken_frozen=0, differ=0)
        for s in stems:
            D = cache.load_json(Y.OUT / f"sys_{s}.json"); raw = {r["id"]: r for r in cache.load_json(Y.P / f"A_{s}_lcr4.json")}; Z = cache.load_json(Y.OUT / f"zoomed_{s}.json"); V = cache.load_json(Y.OUT / f"verb_{s}.json"); z = np.load(Y.config.CACHE / f"learned/tag_{s.split('-')[0]}.npz"); names = list(map(str, z["names"])); seen = {str(i): dict(zip(names, map(float, v))) for i, v in zip(z["ids"], z["logits"])}; base |= {i: r["draft"] for i, r in raw.items()}; now = Y.captions(s)["system"]; new = dict(now)
            for i, v in D["doubted"].items():
                n["doubted"] += 1; draft = C.words(D["spelt"].get(i, raw[i]["draft"])); w = v["word"]; b = lambda o, i=i: B(seen[i][o]); cls = next((c["cls"] for c in raw[i]["claims"] if coco_object(raw[i]["draft"], c, metric) == w), None); t = Z.get(i, {}).get(cls, {}).get("plus_look") if cls else None
                ok = lambda x: bool(x) and C.words(x) != draft and w not in said(C.words(x)) and not C.broken(C.words(x), draft) and real(C.words(x)) and all(b(o) >= .5 for o in said(C.words(x)))
                if not t:
                    continue
                t = C.words(t); f = v["edits"]["re_look"]; n["reach"] += 1; n["passed_trained"] += ok(t); n["passed_frozen"] += ok(f); n["kept_word_trained"] += w in said(t); n["kept_word_frozen"] += w in said(C.words(f or "")); new[i] = t if ok(t) else v["text"]["system"]; new[i] = new[i] if new[i] != C.words(draft) else now[i]
                n["taken_trained"] += new[i] == t; n["taken_frozen"] += v["text"]["system"] == f; n["differ"] += C.words(new[i]) != C.words(now[i]); texts[f"{src}|{i}"] = dict(B0=C.words(raw[i]["draft"]), LCR=C.words(now[i]), trained=C.words(new[i]), word=w, first_trained=t, first_frozen=f)
            for a, c in (("LCR", now), ("trained first", new)):
                S.setdefault(a, {}).update(L.actions(c, V))
        M = {i: coco.row(i) for i in base}; m = {a: ev(c, base, M, metric) for a, c in dict(B0=base, **S).items()}; K = np.random.default_rng(415).integers(0, len(base), (4000, len(base))); band = lambda x: [round(float(x.mean()), 4), *np.quantile(x[K].mean(1), [.025, .975]).round(4).tolist()]; r = dict(counts=n)
        for a, x in m.items():
            q = x.sum(0); r[a] = dict(U=band(C.utility(x)), CHAIR_i=round(float(100 * q[2] / q[1]), 3), CIDEr=round(float(x[:, 0].mean()), 4), removed=[int(q[7]), int(q[8])], added=[int(q[9]), int(q[10])])
        a, b = m["trained first"], m["LCR"]; ch = lambda x: 100 * x[K][:, :, 2].sum(1) / x[K][:, :, 1].sum(1); r["trained - LCR"] = dict(U=band(C.utility(a) - C.utility(b)), CIDEr=band(a[:, 0] - b[:, 0]), CHAIR_i=[round(r["trained first"]["CHAIR_i"] - r["LCR"]["CHAIR_i"], 3), *np.quantile(ch(a) - ch(b), [.025, .975]).round(3).tolist()]); R[src] = r; print(src); [print("  ", k, v) for k, v in r.items()]
    cache.save_json(R, HERE / "stored.json"); cache.save_json(texts, HERE / "tmp/stored_texts.json")


if __name__ == "__main__":
    main()
