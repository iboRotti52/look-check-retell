"""The one-word repair of the one-person question (protocol, "tek kelimelik onarım").   python person_word_repair.py sheets | read   CPU"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "")]
from lcr import cache, coco  # noqa: E402

coco.register(); OUT = ROOT / "explore/combined/out"; STEMS = ("B", "B-git"); LOW, HIGH, OTHER = math.log(.2), math.log(.5), -2.


TAG, TEXTS, TIMES, SLACK = "fresh_person_word", "word_texts", 2, .05              # person_eye_repair.py sets its own


def edits():
    """{key: (kind, draft, new)}: at the person whom Look shows, the word with the lowest share below .2 whose best rival has .5; not if the whole sentence fits another person"""
    from person_word import say
    T = {}
    for s in STEMS:
        for i, v in cache.load_json(OUT / f"shares_{s}.json").items():
            k = v["person"]; Q = [(own[k], kind, w, rival[k]) for kind, w, own, rival, p in v["asked"] if own[k] < LOW and p[k] >= HIGH]
            w_ = v["draft"].split(); Q = [q for q in Q if q[1] == "person" or q[1] == "colour" and w_.count(q[2]) == 1 and "and" not in w_[max(w_.index(q[2]) - 1, 0):w_.index(q[2]) + 2]]      # no action (broken English), one-coloured garments only: narrowed before any label
            if not Q or max(v["fits"]) >= OTHER:
                continue
            _, kind, w, r = min(Q); t = v["draft"]; ws = t.split()
            if kind == "person":
                new = say(t, w, r)
            else:
                j = ws.index(w); ws[j] = r; ws[j - 1] = ("an" if r[0] in "aeiou" else "a") if ws[j - 1] in ("a", "an") else ws[j - 1]; new = " ".join(ws)
            if new and new != t:
                T[f"{s}|{i}"] = (kind, t, new)
    return T


def sheets():
    import collections
    import shutil

    import exam_judge as X
    import judge_distinct as J
    import named
    T = edits(); print(len(T), collections.Counter(k for k, _, _ in T.values())); [print("  ", k, "|", a, "=>", b) for k, a, b in list(T.values())[::max(len(T) // 24, 1)]]
    p = ROOT / f"output/fresh_person/{TEXTS}.json"; cache.save_json({f"{k}|{key.split('|')[1]}" if False else key: dict(B0=a, person=b, kind=k) for key, (k, a, b) in T.items()}, p); named.fetch = lambda ids: None; J.make(TAG, str(p), "B0", "person"); o = ROOT / "output/judge" / TAG; v = o.with_name(f"{TAG}_view"); shutil.copytree(o / "sheets", v / "sheets"); n = len(cache.load_json(o / "key.json")["items"]); (v / "JUDGE.md").write_text((X.HERE / "JUDGE.md").read_text().rstrip() + "\n\n" + X.RULES + X.SCORE_RULES.replace("LAST", str(n))); print(n, "images", len(list((v / "sheets").iterdir())), "sheets")


def read():
    K, L, kind = cache.load_json(ROOT / f"output/judge/{TAG}/key.json")["items"], json.loads((ROOT / f"output/judge/{TAG}_view/labels.json").read_text()), {k: v["kind"] for k, v in cache.load_json(ROOT / f"output/fresh_person/{TEXTS}.json").items()}; assert all(set(L[str(m + 1)]) == set(k["printed"]) for m, k in enumerate(K)); z = [(k["id"], L[str(m + 1)][k["letters"]["person"]], L[str(m + 1)][k["letters"]["B0"]], kind[k["key"]]) for m, k in enumerate(K)]; R = {}
    for name in ("all", "person", "colour", "action"):
        y = [x for x in z if name in ("all", x[3])]
        if not y:
            continue
        d = np.array([a["score"] - b["score"] for _, a, b, _ in y], float); _, g = np.unique([x[0] for x in y], return_inverse=True); w = np.random.default_rng(415).multinomial(g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), 5000)[:, g]; ab = [sum(x[k]["absent"] for x in y) for k in (2, 1)]
        R[name] = r = dict(n=len(d), better=int((d > 0).sum()), worse=int((d < 0).sum()), tie=int((d == 0).sum()), mean=round(float(d.mean()), 2), ci95=np.quantile(w @ d / np.maximum(w.sum(1), 1), [.025, .975]).round(2).tolist(), absent=ab); r["pass"] = bool(len(d) >= 15 and r["better"] >= TIMES * r["worse"] and r["ci95"][0] > 0 and ab[1] - ab[0] <= SLACK * len(d)); print(name, r)
    cache.save_json(R, HERE / f"judged_{TAG}.json")


if __name__ == "__main__":
    dict(sheets=sheets, read=read)[sys.argv[1]]()
