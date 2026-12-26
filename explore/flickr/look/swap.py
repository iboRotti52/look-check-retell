"""Step 2 with each caption's OWN maps, and step 3 (natural errors of the drafts). CPU after maps.py, which.py, maps.py second. -> swap_{split}.json"""
from which import *
from edit import bare, swapped, text
from scipy.stats import rankdata


def auc(y, v):
    p = int(y.sum()); q = len(y) - p
    if not p or not q: raise ValueError
    return (rankdata(v)[y == 1].sum() - p * (p + 1) / 2) / (p * q)


def table(X, y, ids, main, rivals, n=400):
    s = {k: np.array([x[k] for x in X], float) for k in X[0]}; y = np.array(y); au = lambda k, i: auc(y[i], s[k][i])
    return dict(n=len(y), true=int(y.sum()), images=len(set(ids)), auc={k: boot(lambda i, k=k: au(k, i), ids, n) for k in s}, gap={f"{a} - {b}": boot(lambda i, a=a, b=b: au(a, i) - au(b, i), ids, n) for a in main for b in rivals})


def read(S, amap, noun, col, rng):
    pl = places(S, amap, noun, col, rng); keep = {k: v for k, v in pl.items() if k not in ("look_noun", "look_noun+det")}; r = {k: S.true(i, noun, col) for k, i in keep.items()}; r["whole"] = float(np.min([S.logit(f"{x} {noun}").max() for x in col])); return r, pl


if __name__ == "__main__":
    split = sys.argv[1]; Q = queries(); owl = cache.OwlCache("train" if split == "B" else split); g = lambda n: pickle.load(open(HERE / f"tmp/maps_{n}_{split}.pkl", "rb")); A, B, D = g("human"), g("second"), g("draft"); rng = np.random.default_rng(415); R = {}; X, y, ids, kd, hit = [], [], [], [], []
    at = lambda m, k: norm(m["att"][m["pos"][k] - 1])
    for j in pickle.load(open(HERE / f"tmp/which_{split}.pkl", "rb")):
        if not j["swap"]: continue
        S = Scene(owl[data.parse_id(j["id"])[1]], Q); ws = claims.words(j["cap"]); b, bi = bare(ws, j["ci"], j["j"]); mb = B[j["id"], text(b)]; h = int(look.iou(np.array(j["G"][0], np.float32), S.b).argmax())
        for lab, col in ((1, j["said"][:1]), (0, j["swap"])):
            t, ti = swapped(ws, j["ci"], j["j"], col[0]); mt = B[j["id"], text(t)]
            if mt["words"][:ti + 1] != t[:ti + 1] or mb["words"][:bi + 1] != b[:bi + 1]: print("words", t); continue
            r, pl = read(S, dict(look_colour=at(mt, j["ci"]), look_own_noun=at(mt, ti), look_bare=at(mb, bi), look_noun=at(mt, ti)), j["noun"], col, rng); r["human_box"] = S.true(h, j["noun"], col); X.append(r); y.append(lab); ids.append(j["id"]); kd.append(j["kind"]); hit.append({k: float(look.iou(S.b[i], np.array(j["G"], np.float32)).max() >= .5) for k, i in pl.items()})
    L = ("look_colour", "look_bare", "look_own_noun", "look_bare+det"); V = ("detector", "detector_phrase", "largest", "whole")
    for name, f in dict(swap=lambda k: True, swap_wear=lambda k: k != "dog", swap_dog=lambda k: k == "dog").items():
        i = [n for n, k in enumerate(kd) if f(k)]; R[name] = table([X[n] for n in i], [y[n] for n in i], [ids[n] for n in i], L, V); R[name]["place_hit_true_caption"] = {k: round(np.mean([hit[n][k] for n in i if y[n]]), 3) for k in hit[0]}; R[name]["place_hit_swapped_caption"] = {k: round(np.mean([hit[n][k] for n in i if not y[n]]), 3) for k in hit[0]}
    # step 3: the drafts
    T = []
    for d in pickle.load(open(HERE / "tmp/items.pkl", "rb"))[split]:
        S = Scene(owl[data.parse_id(d["id"])[1]], Q); ws = claims.words(d["draft"]); b, bi = bare(ws, d["ci"], d["j"]); m, mb = D[d["id"], d["draft"]], B[d["id"], text(b)]
        if m["words"][:d["j"] + 1] != ws[:d["j"] + 1] or mb["words"][:bi + 1] != b[:bi + 1]: R["skipped"] = R.get("skipped", 0) + 1; continue
        r, pl = read(S, dict(look_colour=at(m, d["ci"]), look_own_noun=at(m, d["j"]), look_bare=at(mb, bi), look_noun=at(m, d["j"])), d["noun"], d["said"], rng); T.append(dict(d, read=r, box={k: S.b[i].tolist() for k, i in pl.items()}, best={k: NAMES[int(S.colours(i, d["noun"]).argmax())] for k, i in pl.items()}))
    pickle.dump(T, open(HERE / f"tmp/drafts_{split}.pkl", "wb"))
    def add(name, K, y):
        if 5 <= sum(y) <= len(y) - 5: R[name] = table([k["read"] for k in K], y, [k["id"] for k in K], L, V)
        else: R[name] = dict(n=len(y), true=int(sum(y)))
    for name, f in dict(drafts_all=lambda d: True, drafts_wear=lambda d: d["kind"] != "dog", drafts_dog=lambda d: d["kind"] == "dog", drafts_wear_several=lambda d: d["kind"] != "dog" and d["people"] >= 2).items():
        K = [d for d in T if d["wrong"] is not None and f(d)]; add(name, K, [int(not d["wrong"]) for d in K])
    if split == "B":
        lab = json.load(open(HERE / "tmp/read/labels.json")); key = json.load(open(HERE / "tmp/read/key.json")); by = {(d["id"], d["ci"]): d for d in T}; K = [(by[k["id"], k["ci"]], lab[str(n)]) for n, k in enumerate(key, 1) if (k["id"], k["ci"]) in by and lab[str(n)] in "TSCN"]; add("drafts_read_blind", [k for k, _ in K], [int(l == "T") for _, l in K]); mine = {25, 35, 152, 49, 88, 126, 157}; K = [(by[k["id"], k["ci"]], n in mine) for n, k in enumerate(key, 1) if (k["id"], k["ci"]) in by and (lab[str(n)] == "T" or n in mine)]; add("drafts_read_clear_mixtures", [k for k, _ in K], [int(not m) for _, m in K])
    json.dump(R, open(HERE / f"swap_{split}.json", "w"), indent=1)
    for k, v in R.items():
        if isinstance(v, dict) and "auc" in v: print(k, v["n"], v["true"], "\n  ", {a: b for a, b in v["auc"].items()}, "\n  ", v["gap"], "\n  ", v.get("place_hit_true_caption"), v.get("place_hit_swapped_caption"))
        else: print(k, v)
