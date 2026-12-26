"""The number slot asked of the word eye, which knows "dog" and "dogs" apart and the words two, three, several: odds of the other number against the stated one. Census + exam.json (development), random 200 (already read once). CPU."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "roots/eylem_sayi")); import number as N; sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.modules.pop("signals", None)
from read import *
import words as W
import pool as P


def odds(i, t):
    """[(log odds that another number is meant, phrase, direction)] for each counted noun"""
    E = eyes(i); w = lambda x: float(E.w[i][E.at[x]]) if x in E.at else None; o = []
    for c, v in W.counts(t, P.metric).items():
        n = v[2].split()[-1]; s, pl = N.singular(n), N.plural(N.singular(n))
        if s == pl: continue
        a, b = w(s), w(pl); many = v[0] >= 2 or v[1]
        if a is None or b is None: continue
        if not many: o.append((math.log((b + .01) / (a + .01)), v[2], "up"))
        elif v[0] == 2 and not v[1]: o.append((math.log((max(w("three"), w("several"), w("group")) + .01) / (w("two") + .01)), v[2], "two up"))
        else: o.append((math.log((a + .01) / (b + .01)), v[2], "down"))
    return o


if __name__ == "__main__":
    setup([Eyes(f"cocofit{k}") for k in range(3)]); X = L(ROOT / "explore/roots/eylem_sayi/exam.json")["items"]; r = []
    for e in X:
        if e["kind"] == "count" and e["label"] != "unclear":
            q = [x for x in odds(e["image"], norm(e["caption"])) if x[1] == e["phrase"]]
            if q: r.append((q[0], e["label"] == "wrong", e["better"], e["caption"]))
    show("exam: word eye, other number against the stated", [x[1] for x in r], [x[0][0] for x in r], ks=(5, 10, 15, 20))
    for d in ("up", "two up", "down"): q = [x for x in r if x[0][2] == d]; show(f"exam, {d}", [x[1] for x in q], [x[0][0] for x in q], ks=(5, 10))
    for S in ("census", "random"):
        if S == "census": K, Y = L(J / "census/key.json"), L(J / "census/labels.json"); F = [(k["id"], norm(k["caption"]), Y[str(n + 1)]) for n, k in enumerate(K)]
        else: F = [(i, t, f) for i, t, f, _ in random_set("all_random", "LCR")]
        q = [(max(o), f, t) for i, t, f in F if (o := odds(i, t))]; show(f"{S}: count fault", [bool(f["count"]) for _, f, _ in q], [o[0] for o, *_ in q], ks=(5, 10, 20))
        for o, f, t in sorted(q, key=lambda x: -x[0][0])[:12]: print("  ", "X" if f["count"] else " ", round(o[0], 2), o[1:], t)
