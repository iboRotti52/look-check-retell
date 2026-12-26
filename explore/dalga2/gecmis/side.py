"""Three cheap questions on the stored cocodev files: threshold .5, one repair per caption, how often each repair step writes. -> side.json"""
import json, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path.insert(0, str(ROOT / "explore/genel/ilk_ilkeler"))
from pool import Eyes, metric, norm, coco  # noqa: E402
J = lambda f: json.load(open(f)); F = J(HERE / "tmp/finals.json"); R = {}; T = {}
def truth(i): return set(J_T[i]) if i in J_T else set()
import inspect
E = {s: Eyes(s) for s in ("cocodev0", "cocodev1")}
inst = J(coco.ROOT / "instances_val2014.json"); name = {c["id"]: metric.node[c["name"]] for c in inst["categories"]}; own = {}
for s in E:
    for i in F[s]["system"]: own[coco.row(i)["image_id"]] = i; T[i] = {o for t in coco.row(i)["captions"] for o in metric.mentions(t)}
for a in inst["annotations"]:
    if a["image_id"] in own: T[own[a["image_id"]]].add(name[a["category_id"]])
for s in F:
    e = E[s.split("-")[0]]; g = "git" if "git" in s else "ours"
    for i, t in F[s]["words"].items():
        for o, p in e.objects(i, t).items():
            b = "<.5" if p < .5 else ".5-.636" if p < .636 else ".636-.8" if p < .8 else ">=.8"; R.setdefault(f"{g}: claims before repair, belief {b}", Counter())["right" if o in T[i] else "wrong"] += 1
    for i, t in F[s]["system"].items():
        o = e.objects(i, norm(t)); v = e.verbs(i, norm(t)); c = R.setdefault(f"{g}: final captions", Counter()); c["all"] += 1; c["a doubted object left"] += any(p < .5 for p in o.values()); c["verb under .2 left"] += any(p < .2 for p in v.values())
        d = J_S[s]["doubted"] if (J_S := globals().setdefault("J_S", {})) and s in J_S else J_S.setdefault(s, J(ROOT / f"explore/combined/out/sys_{s}.json"))["doubted"]
        if i in d: c["object repaired"] += 1; c["object repaired and verb under .2 in the new caption"] += any(p < .2 for p in v.values())
for k, v in R.items(): print(k, dict(v))
json.dump(R, open(HERE / "side.json", "w"), indent=1)
