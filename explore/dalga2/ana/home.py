"""Flickr8k validation: the system with the second eye against the system as it is.   python home.py [sheets]  CPU, from the rehearsal's stored parts"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "")]
import exam_judge as J  # noqa: E402
import home_eye as H  # noqa: E402
import lcr_rows as L  # noqa: E402
from lcr import cache, coco, config  # noqa: E402

coco.register(); C0 = config.CACHE; J.source(True); H.own_data.OUT = J.R.Y.OUT; H.own_data.EYE = config.CACHE / "learned/own"; raw_people = config.CACHE / "learned/own/people/raw/validation.npz"
if not raw_people.exists():
    raw_people.parent.mkdir(parents=True, exist_ok=True); raw_people.symlink_to((C0 / "learned/curve/fliceye_v2/tag_validation.npz").resolve())
n, T = L.Y.C.words, {}
for s in ("validation", "validation-git"):
    raw = {r["id"]: r["draft"] for r in cache.load_json(L.Y.P / f"A_{s}_lcr4.json")}; S = L.rows(s)["system"]; E, K = L.one_repair.Belief("validation"), L.one_repair.doubts(s)[0]; new = {i: L.once(t) for i, t in H.repair(s, S, raw, set(K), E).items()}; D = cache.load_json(H.own_data.OUT / f"own_things/sys_{s}.json")["doubted"]; q = {i for i in raw if n(new[i]) != n(S[i])}
    print(s, "changed now", sum(n(S[i]) != n(raw[i]) for i in raw), "-> with the second eye", sum(n(new[i]) != n(raw[i]) for i in raw), "|", len(q), "differ: things", sum(i in D for i in q), "people", sum(i not in D for i in q), "| doubted things without a repair", sum(i in D and i not in K and i not in q for i in raw))
    T |= {f"{s}:{'thing' if i in D else 'person'}|{i}": dict(B0=n(raw[i]), LCR=n(S[i]), both=n(new[i])) for i in q}
p = HERE / "home_texts.json"; cache.save_json(T, p); [print("  ", k.split("|")[0], v["LCR"], "=>", v["both"]) for k, v in list(T.items())[::max(len(T) // 16, 1)]]
if len(sys.argv) > 1:
    import named
    named.fetch = lambda ids: None; J.J.make("final_home", str(p), "B0", "LCR", "both")
