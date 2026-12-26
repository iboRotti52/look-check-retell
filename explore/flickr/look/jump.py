"""Post hoc: the attention jumps between colour and noun. CPU -> jump.json"""
from swap import *
cos = lambda a, b: float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)); at = lambda m, k: norm(m["att"][m["pos"][k] - 1]); R = {}
for split in ("B", "validation"):
    M, B, D = (pickle.load(open(HERE / f"tmp/maps_{n}_{split}.pkl", "rb")) for n in ("human", "second", "draft")); y, s, ids = [], [], []
    for j in pickle.load(open(HERE / f"tmp/which_{split}.pkl", "rb")):
        if j["swap"]:
            ws = claims.words(j["cap"])
            for lab, col in ((1, j["said"][:1]), (0, j["swap"])):
                t, ti = swapped(ws, j["ci"], j["j"], col[0]); m = B[j["id"], text(t)]
                if m["words"][:ti + 1] == t[:ti + 1]: y.append(lab); s.append(cos(at(m, j["ci"]), at(m, ti))); ids.append(j["id"])
    f = lambda y, s, ids: dict(n=len(y), wrong=len(y) - int(sum(y)), auc=boot(lambda i, y=np.array(y), s=np.array(s): auc(y[i], s[i]), ids)); R[f"swap_{split}"] = f(y, s, ids); T = pickle.load(open(HERE / f"tmp/drafts_{split}.pkl", "rb")); c = lambda d: cos(at(D[d["id"], d["draft"]], d["ci"]), at(D[d["id"], d["draft"]], d["j"]))
    for n, g in dict(all=lambda d: True, wear=lambda d: d["kind"] != "dog", wear_several=lambda d: d["kind"] != "dog" and d["people"] > 1).items(): K = [d for d in T if d["wrong"] is not None and g(d)]; R[f"drafts_{n}_{split}"] = f([int(not d["wrong"]) for d in K], [c(d) for d in K], [d["id"] for d in K])
    if split == "B":
        lab = json.load(open(HERE / "tmp/read/labels.json")); by = {(d["id"], d["ci"]): d for d in T}; K = [(by[k["id"], k["ci"]], int(lab[str(n)] == "T")) for n, k in enumerate(json.load(open(HERE / "tmp/read/key.json")), 1) if (k["id"], k["ci"]) in by and lab[str(n)] != "U"]; R["read_B"] = f([v for _, v in K], [c(d) for d, _ in K], [d["id"] for d, _ in K])
json.dump(R, open(HERE / "jump.json", "w"), indent=1); [print(k, v) for k, v in R.items()]
