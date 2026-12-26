"""Reads the blind exam kalan_hata_1 and joins it with the unseen verb_fit judging -> exam_result.json. CPU."""
from common import *

J = cache.load_json; out = ROOT / "output/judge/kalan_hata_1"; K, L = J(out / "key.json")["items"], J(out / "labels.json"); G = {}
for n, k in enumerate(K):
    x, y = (L[str(n + 1)][k["letters"][a]] for a in ("draft", "new")); G.setdefault(k["source"][:4] if k["source"].startswith("once") else k["source"][0], []).append(dict(n=n + 1, id=k["id"], src=k["source"], d=y["score"] - x["score"], absent=(x["absent"], y["absent"]), broken=(x["broken"], y["broken"]), draft=k["draft"], new=k["new"]))


def count(q):
    d = np.array([r["d"] for r in q], float); b = d[np.random.default_rng(415).integers(0, len(d), (5000, len(d)))].mean(1); s = lambda f, j: sum(r[f][j] for r in q) if "broken" in q[0] else None
    return dict(n=len(q), better=int((d > 0).sum()), worse=int((d < 0).sum()), tie=int((d == 0).sum()), mean=round(float(d.mean()), 3), ci95=np.quantile(b, [.025, .975]).round(3).tolist(), absent=[s("absent", 0), s("absent", 1)], broken=[s("broken", 0), s("broken", 1)])


V = J(HERE / "tmp/verb_rows.json")["ALL UNSEEN verb_fit"]; g = lambda r: r["verb"] in ("play", "look"); c = lambda q: [dict(d=r["d"]) for r in q]
R = {"say it once": count(G["once"]), "say it once, our captioner": count([r for r in G["once"] if r["src"] == "once"]), "play/look repairs, new": count(G["A"]), "other action repairs, new": count(G["O"]),
     "play/look, new + verb_fit": count(c(G["A"]) + c([r for r in V if g(r)])), "others, new + verb_fit": count(c(G["O"]) + c([r for r in V if not g(r)]))}
a = R["say it once"]; b = R["play/look, new + verb_fit"]; R["adopt say it once"] = bool(a["better"] >= 5 * a["worse"] and a["worse"] <= .05 * a["n"]); R["adopt rule A"] = bool(b["worse"] > b["better"] and b["mean"] <= 0)
[print(k, v) for k, v in R.items()]; cache.save_json(R, HERE / "exam_result.json")
for r in G["once"]:
    if r["d"] <= 0: print("ONCE", r["n"], r["src"], r["d"], r["draft"], "->", r["new"], r["absent"], r["broken"])
for r in G["A"]: print("A", r["src"], r["d"], r["draft"], "->", r["new"])
