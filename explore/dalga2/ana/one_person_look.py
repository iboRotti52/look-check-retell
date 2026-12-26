"""Which person should be asked: the best one, the largest, or the one where the captioner looked when it wrote the person's word (Look)?   CPU, from one_person_scores.json and the stored Look boxes"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(HERE), str(ROOT)]
import one_person as O  # noqa: E402
from lcr import cache, config  # noqa: E402

R, J, B = cache.load_json(O.OUT), O.judged(), O.people(); rec = {r["id"]: r for r in cache.load_json(config.CACHE / "pipeline/A_validation_lcr4.json")}; rows = []
c = next(iter(rec.values()))["claims"][0]; print({k: (list(v)[:12] if isinstance(v, dict) else v) for k, v in c.items()})
area = lambda b: (b[2] - b[0]) * (b[3] - b[1]); inter = lambda a, b: max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); iou = lambda a, b: inter(a, b) / (area(a) + area(b) - inter(a, b) + 1e-9)
for key, r in R.items():
    i, t = key.split("|", 1); w = next(x for x in O.toks(t) if x in O.PEOPLE); s = [sum(p) for p in r["persons"]]; P = B[i]; y = bool({"attribute", "action"} & set(J[(i, t)])); look = None
    for c in rec[i]["claims"]:
        if w in O.toks(str(c.get("word", c.get("surface", c.get("claim", ""))))) or c.get("cls") == w or c.get("claim") == w:
            G = [(g["box"], g.get("attention_weight", 1)) for g in c["rec_att"].get("regions", [])] or ([(c["rec_att"]["box"], 1)] if c["rec_att"].get("box") else [])
            if G:
                v = [sum(a * inter(g, b) / (area(g) + 1e-9) * (area(g) > 0) for g, a in G) + .3 * max(iou(g, b) for g, _ in G) for b in P]; look = int(np.argmax(v)) if max(v) > .05 else None
            break
    rows.append((y, max(s), s[int(np.argmax([area(b) for b in P]))], s[look] if look is not None else None, sum(r["whole"]), look is not None and look == int(np.argmax(s)), np.mean(s)))
y = np.array([r[0] for r in rows]); auc = lambda s, y: float(np.mean((s[y][:, None] < s[~y][None]) + .5 * (s[y][:, None] == s[~y][None])))
print(len(y), int(y.sum()), "all:", {n: round(auc(np.array([r[k] for r in rows]), y), 3) for n, k in (("best person", 1), ("largest person", 2), ("whole picture", 4), ("mean over persons", 6))})
m = np.array([r[3] is not None for r in rows]); print("with a Look box:", int(m.sum()), int(y[m].sum()), {n: round(auc(np.array([r[k] for r, q in zip(rows, m) if q], float), y[m]), 3) for n, k in (("Look's person", 3), ("best person", 1), ("largest person", 2), ("whole picture", 4))}, "| Look picks the best person in", sum(r[5] for r in rows), "| by chance", round(sum(1 / len(B[k.split('|')[0]]) for k, q in zip(R, m) if q), 1))
v = np.array([r[3] if r[3] is not None else r[2] for r in rows]); nq = np.array([len(r["kinds"]) for r in R.values()]); print("asked: Look's person, else the largest: AUROC", round(auc(v, y), 3), "| per question", round(auc(v / nq, y), 3)); [print(f"   below {t}: {int((v < t).sum())} doubted, {int((y & (v < t)).sum())} wrong") for t in (-6, -5, -4.5, -4, -3.5, -3, -2.5, -2)]; print("   fine captions, quantiles", np.quantile(v[~y], [.1, .25, .5, .75]).round(2))
