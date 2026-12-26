"""Every stored verdict of a blind AI judge on a whole caption of cocofit / cocodev / validation, one row per printed caption and round. CPU."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/genel/ilk_ilkeler")]
import numpy as np
from pool import cache, norm
J = ROOT / "output/judge"
CLAUDE = "retell stack chain_fit seeing_fit seeing_dev pool_fit sys2_fit sys2_dev look_words order_fit verb_fit verb_dev tell_fit final_beam final_git final_flickr".split()
ASTRA = "final_second final_own flickr_retell ilk_ilkeler_say ilk_ilkeler_dev ilk_ilkeler_doubt supheci_rand kalan_hata_1".split()
FORM = "all_random flickr_olcum".split()          # Astra with FAULTS.md
KINDS = ("object", "action", "count", "attribute", "broken")
def readings():
    out = []
    for judge, tags in (("claude", CLAUDE), ("astra", ASTRA), ("form", FORM)):
        for tag in tags:
            K, L = cache.load_json(J / tag / "key.json"), cache.load_json(J / tag / "labels.json"); K = K["items"] if isinstance(K, dict) else K
            for n, k in enumerate(K):
                pr = k.get("printed") or {l: k[a] for l, a in k["letters"].items()}; lab = L[str(n + 1)]
                arms = {}
                for x, z in k["letters"].items(): l, a = (z, x) if z in pr and len(z) == 1 else (x, z); arms.setdefault(l, []).append(a)
                seen = {}
                for l, t in pr.items():
                    v, t = lab[l], norm(t)
                    if not t or t in seen: continue
                    seen[t] = 1; form = judge == "form"; y = any(v[c] for c in KINDS) if form else v["score"] <= 3
                    out.append(dict(id=k["id"], t=t, tag=tag, judge=judge, y=bool(y), score=None if form else v["score"], kinds={c: v[c] for c in KINDS} if form else None, absent=None if form else v["absent"], broken=v["broken"], arms=arms.get(l, []), source=k.get("source", "")))
    for n, k in enumerate(cache.load_json(J / "census/key.json")["items"] if isinstance(cache.load_json(J / "census/key.json"), dict) else cache.load_json(J / "census/key.json")):
        v = cache.load_json(J / "census/labels.json")[str(n + 1)]; q = {c: v[c] for c in KINDS} | dict(object=max(v["object"], v["person"])); out.append(dict(id=k["id"], t=norm(k["caption"]), tag="census", judge="claude", y=bool(any(q.values())), score=v["score"], kinds=q, absent=None, broken=v["broken"], arms=["old"], source="beam"))
    return out
if __name__ == "__main__":
    from collections import Counter, defaultdict
    R = readings(); print(len(R), "readings,", len({(r["id"], r["t"]) for r in R}), "captions,", len({r["id"] for r in R}), "pictures")
    for tag in dict.fromkeys(r["tag"] for r in R): q = [r for r in R if r["tag"] == tag]; print(f"{tag:20s} {q[0]['judge']:7s} n {len(q):4d} pictures {len({r['id'] for r in q}):4d} faulty {np.mean([r['y'] for r in q]):.2f}")
