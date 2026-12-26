"""Doubt from the nearest alternative of every slot, read by the matcher. python pairs.py census | exam | random. CPU. -> pairs_<set>.json"""
import sys
from read import *
import read
import pool as P
SET = sys.argv[1]


def doubt(i, t, A, kinds, rule):
    """most doubted slot: (value, slot, alternative)"""
    z = Z[i]; by = {}
    for w, k, a, s in A:
        if k in kinds and s in z: by.setdefault((w, k), []).append((z[s] - z[t], a))
    if not by: return (-99., None, None)
    v = {q: max(x) for q, x in by.items()}
    if rule == "soft": v = {q: (sum(1 / (1 + math.exp(-d)) for d, _ in x) / len(x), max(x)[1]) for q, x in by.items()}
    q = max(v, key=lambda q: v[q][0]); return (v[q][0], q[0], v[q][1])


if __name__ == "__main__":
    A = [r for r in L(HERE / "tmp/alts.json")[SET] if r[1] in Z.get(r[0], {}) and all(b[3] in Z[r[0]] for b in r[2])]; print(SET, len(A), "captions read"); ALL = ("noun", "verb", "adjective", "number")
    if SET == "census": K, Y = L(J / "census/key.json"), L(J / "census/labels.json"); F = {(k["id"], norm(k["caption"])): {a: bool(Y[str(n + 1)][b]) for a, b in dict(object="object", action="action", count="count", attribute="attribute", broken="broken").items()} | {"object": bool(Y[str(n + 1)]["object"] or Y[str(n + 1)]["person"])} for n, k in enumerate(K)}
    elif SET == "random": F = {(i, t): {k: bool(f[k]) for k in KINDS[1:]} for i, t, f, _ in random_set("all_random", "LCR")}
    if SET in ("census", "random"):
        y = [any(F[r[0], r[1]].values()) for r in A]; kd = {k: [F[r[0], r[1]][k] for r in A] for k in KINDS[1:]}
        for rule in ("max", "soft"):
            for name, ks in dict(every=ALL, number=("number",), verb=("verb",), noun=("noun",), adjective=("adjective",)).items():
                d = [doubt(r[0], r[1], r[2], ks, rule) for r in A]; show(f"{SET} {rule} {name}", y, [x[0] for x in d], kd)
        d = [doubt(*r, ALL, "max") for r in A]
        for n in np.argsort([-x[0] for x in d])[:20]: print("  X" if y[n] else "   ", round(d[n][0], 2), f"{d[n][1]} -> {d[n][2]}", "|", A[n][1], [k for k in kd if kd[k][n]])
        print("faulty captions whose most doubted slot is not in the top 20:"); [print("    ", round(d[n][0], 2), f"{d[n][1]} -> {d[n][2]}", "|", A[n][1], [k for k in kd if kd[k][n]]) for n in range(len(A)) if y[n] and n not in set(np.argsort([-x[0] for x in d])[:20])][:0]
    json.dump(OUT, open(HERE / f"pairs_{SET}.json", "w"), indent=1)
