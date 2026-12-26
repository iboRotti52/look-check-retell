"""Are the faults that remain in our final captions ones that Check doubted and Retell could not remove? (asked by Astra; protocol, "Astra: teşhis")   CPU
Final captions of the two-eyed system on Flickr8k validation that a random fault round has judged."""
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "")]
import exam_judge as J  # noqa: E402
from lcr import cache, coco  # noqa: E402

coco.register(); J.source(True); n, s, F = J.R.Y.C.words, "validation", ("object", "action", "count", "attribute", "broken"); S = J.R.rows(s)["system"]; raw = {r["id"]: r["draft"] for r in cache.load_json(J.R.Y.P / f"A_{s}_lcr4.json")}
E, K = J.R.one_repair.Belief(s), J.R.one_repair.doubts(s)[0]; V = cache.load_json(J.R.Y.OUT / f"verb_{s}.json"); H = J.R.home_eye; h = H.Home(s); D = cache.load_json(H.own_data.OUT / f"own_things/sys_{s}.json")["doubted"]; seen = {}
for t in ("all_rehearse_flickr_beam_faults", "old_random_rehearse_flickr_beam_faults"):
    key, L = json.loads((ROOT / f"output/judge/{t}/key.json").read_text())["items"], json.loads((ROOT / f"output/judge/{t}_view/labels.json").read_text())
    for m, k in enumerate(key):
        for a, x in k["letters"].items():
            if n(k[a]) == n(S[k["id"]]):
                seen.setdefault(k["id"], {f for f in F if L[str(m + 1)][x][f]})


def doubts(i):
    t = raw[i]; q = set()
    if i in K:
        q |= {"object/word"}
    if i in V:
        q |= {"action"}
    if i in D and h.together(i, D[i]["word"], E) < 0:
        q |= {"second eye: object"}
    if J.R.person_word.doubt(E.eye, i, n(t)):
        q |= {"person"}
    if h.person(i, n(t)):
        q |= {"second eye: person"}
    low = [a["lemma"] for a in J.R.Y.C and __import__("words").actions(n(t)) if (p := E.eye.true(i, a["lemma"])) is not None and p < .2]
    return q, bool(low)


bad = {i: f for i, f in seen.items() if f}; G = collections.Counter(); kinds = collections.defaultdict(collections.Counter); ex = []
for i, f in bad.items():
    q, low = doubts(i); touched = n(S[i]) != n(raw[i]); g = "changed, still faulty" if touched else "doubted, left as it was" if q else "low action belief, no rival sure enough" if low else "nothing doubted"; G[g] += 1; [kinds[g].update([x]) for x in f]
    if g != "nothing doubted":
        ex.append((g, sorted(f), sorted(q), S[i]))
print(len(seen), "final captions judged,", len(bad), "with a fault"); [print("  ", g, c, dict(kinds[g])) for g, c in G.most_common()]; [print("     ", e) for e in sorted(ex)[:26]]
ch = {i for i in raw if n(S[i]) != n(raw[i])}; r = {k: (sum(i in bad for i in q), len(q)) for k, q in dict(changed=[i for i in seen if i in ch], unchanged=[i for i in seen if i not in ch]).items()}; w = {k: r[k][0] / r[k][1] * m for k, m in dict(changed=len(ch), unchanged=len(raw) - len(ch)).items()}; quiet = G["nothing doubted"] / (r["unchanged"][0]) * w["unchanged"] / sum(w.values())
print("judged (faulty, all)", r, "| faulty per 1,000 captions", {k: round(v) for k, v in w.items()}, "| share of the remaining faulty captions: untouched", round(w["unchanged"] / sum(w.values()), 3), ", nothing doubted at all", round(quiet, 3))
cache.save_json(dict(judged=r, faulty_per_1000=w, groups=dict(G), kinds={k: dict(v) for k, v in kinds.items()}, untouched_share=w["unchanged"] / sum(w.values()), nothing_doubted_share=quiet), HERE / "flagged.json")
