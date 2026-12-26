"""Which action repairs were worth making? Rules for dropping them, counted on every blind judging that contains the arm "tell". CPU.

    LCR_DEVICE=cpu .venv/bin/python explore/genel/kalan_hata/verb_rules.py      # -> verb_rules.json
verb_fit is the unseen test (BEKLENTI.md); the final_* losses were read while the rules were written.
"""
from common import *

GENERIC = {"play", "look"}
SETS = {"verb_fit beam": ("verb_fit", "draft", "tell", lambda k: k.startswith("beam|")), "verb_fit n1 n2": ("verb_fit", "draft", "tell", lambda k: not k.startswith("beam|")),
        "final_beam": ("final_beam", "B0", "LCR", None), "final_git": ("final_git", "B0", "LCR", None), "final_flickr own": ("final_flickr", "B0", "LCR", lambda k: not k.split("|")[0].endswith("-git")), "final_flickr git": ("final_flickr", "B0", "LCR", lambda k: k.split("|")[0].endswith("-git"))}


def stem(tag, k):
    if tag == "verb_fit":
        s = k["key"].split("|")[0]; return k["id"][:8] + ("" if s == "beam" else "-" + s)
    return k["source"]


def rows(tag, a, b, keep):
    Q = cache.load_json(ROOT / f"output/judge/{tag}/key.json")["items"]; L = cache.load_json(ROOT / f"output/judge/{tag}/labels.json"); out = []
    for n, k in enumerate(Q):
        if k[a] == k[b] or keep and not keep(k["key"]):
            continue
        s = stem(tag, k); v = verbrec(s if tag != "verb_fit" else k["id"].split("_")[0] + s[8:]).get(k["id"])
        if not v or v["tell"] is None or Y.C.words(k[b]) != v["tell"] or i_object(k, s):
            continue
        x, y = L[str(n + 1)][k["letters"][a]], L[str(n + 1)][k["letters"][b]]; I = k["id"].split("_")[0]; bel = tags(I)[k["id"]]; said = lambda t: {o for o in METRIC.mentions(t) if o != "orange" and B(bel[o]) >= .5}
        out.append(dict(id=k["id"], n=n + 1, verb=v["lemma"], p=v["p"], rival=v["rivals"][0][0], q=v["rivals"][0][1], draft=k[a], tell=k[b], d=y["score"] - x["score"], lost=sorted(said(k[a]) - said(k[b])), absent=(x["absent"], y["absent"])))
    return out


def i_object(k, s):
    return k["id"] in sysrec(k["id"].split("_")[0] + s[8:] if s.startswith("cocofit") else s)["doubted"]


RULES = {"A generic": lambda r: r["verb"] in GENERIC, "B keep": lambda r: bool(r["lost"]), "AB": lambda r: r["verb"] in GENERIC or bool(r["lost"])}
count = lambda q: dict(n=len(q), better=sum(r["d"] > 0 for r in q), worse=sum(r["d"] < 0 for r in q), mean=round(float(np.mean([r["d"] for r in q])), 2) if q else None)

if __name__ == "__main__":
    R = {name: rows(*a) for name, a in SETS.items()}; R["ALL UNSEEN verb_fit"] = R["verb_fit beam"] + R["verb_fit n1 n2"]; R["ALL SEEN final"] = sum((R[s] for s in SETS if s.startswith("final")), []); O = {}
    for s, q in R.items():
        O[s] = dict(all=count(q)) | {f"dropped by {n}": count([r for r in q if f(r)]) for n, f in RULES.items()}; print(s); [print("   ", k, v) for k, v in O[s].items()]
    cache.save_json(O, HERE / "verb_rules.json"); cache.save_json(R, HERE / "tmp/verb_rows.json")
