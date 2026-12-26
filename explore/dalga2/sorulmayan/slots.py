"""The nearest true alternative: one slot of the caption changed ("two dogs" -> "three dogs", "sitting" -> "standing"), both read by the matcher. exam.json (474 claims read from the picture by an AI) and the 360 thing claims. CPU. -> slots.json"""
from read import *
import read
X = L(ROOT / "explore/roots/eylem_sayi/exam.json")["items"]; T = L(HERE / "tmp/slots.json"); lse = lambda v: float(np.logaddexp.reduce(v))


def main():
    setup([Eyes(f"cocofit{k}") for k in range(3)]); R = {}
    for kind in ("count", "action"):
        for src in ("beam", "both"):
            Q = [(e, s) for e, s in zip(X, T) if e["kind"] == kind and s and e["label"] != "unclear" and (src == "both" or e["source"] == "beam") and all(norm(t) in Z.get(e["image"], {}) or t in Z.get(e["image"], {}) for t in s.values())]; g = lambda e, t: Z[e["image"]][t]; y = [e["label"] == "wrong" for e, _ in Q]
            show(f"{kind} {src}: best alternative - itm", y, [max(g(e, t) for t in s.values()) - g(e, norm(e["caption"])) for e, s in Q], ks=(5, 10, 15, 20)); show(f"{kind} {src}: itm of the whole caption", y, [-g(e, norm(e["caption"])) for e, _ in Q], ks=(5, 10, 15, 20))
            if kind == "action":
                q = [n for n, (e, _) in enumerate(Q) if eyes(e["image"]).at.get("?" + (P.W.lemma(e["word"]) or "")) is not None]; show(f"{kind} {src}: ?verb of the word eye", [y[n] for n in q], [-eyes(Q[n][0]["image"]).w[Q[n][0]["image"]][eyes(Q[n][0]["image"]).at["?" + P.W.lemma(Q[n][0]["word"])]] for n in q], ks=(5, 10, 15, 20))
            ok = [(max(s, key=lambda w: g(e, s[w])), e["better"]) for (e, s), w in zip(Q, y) if w]; print("     what the matcher would write / the reader's word:", ok[:14])
    C, Y = L(J / "things/claims.json"), L(J / "things/labels.json"); q = [(c, Y[str(n + 1)]) for n, c in enumerate(C) if Y[str(n + 1)] != "unclear"]
    for nm, f in (("all", lambda c: True), ("beam", lambda c: "-" not in c["stem"])):
        r = [(c, y) for c, y in q if f(c)]; show(f"things {nm}: itm of the whole caption", [y == "no" for _, y in r], [-Z[c["id"]][norm(c["text"])] for c, _ in r])
    K, Y = L(J / "census/key.json"), L(J / "census/labels.json"); y = [any(Y[str(n + 1)][k] for k in ("object", "person", "action", "attribute", "count", "broken")) for n in range(len(K))]; show("census of 120 cocofit captions: itm", y, [-Z[k["id"]][norm(k["caption"])] for k in K], {a: [bool(Y[str(n + 1)][a]) for n in range(len(K))] for a in ("object", "action", "count", "attribute", "broken")})
    json.dump(OUT, open(HERE / "slots.json", "w"), indent=1)


import pool as P  # noqa: E402
if __name__ == "__main__": main()
