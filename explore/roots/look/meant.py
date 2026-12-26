"""Candidate j: what did the wrong word MEAN? The name at Look's place against a rival that knows no place: the whole-image eye's most believed object that the draft does not name. -> meant.json

    python explore/roots/look/meant.py
Truth of naming (no box, so no place is favoured): an object that at least two human captions name and the draft does not.
Use in the system: among the captioner's own 50 captions and the two edits, take the most probable believed one that says this name; if there is none, the most probable believed one (`rank`).
"""
from base import *
import eye_law as EL
import rank_edits as Q
import seeing_edits as E

T, D, sup = table(); C, B, ev, rng = EL.C, E.belief(), EL.ev(), np.random.default_rng(415); PR = {}
for n in range(3):
    q = np.load(config.CACHE / f"learned/probe_own_cocofit{n}.npz"); names = list(map(str, q["names"])); PR |= {str(i): (b.astype(np.float32), s.astype(np.float32)) for i, b, s in zip(q["ids"], q["box"], q["eye"])}
KN = np.array(names)


def name(t, arm):
    d = D[t["src"], t["id"]]; box, s = PR[t["id"]]; ok = np.isfinite(s).all(1); box, s = box[ok], np.exp(s[ok]); s = s / s.sum(1, keepdims=True); ban = set(metric.mentions(d["draft"])) | {t["o"], "orange"}; eye = np.array([d["eye"].get(k, 0.) for k in names]); kin = np.array([sup.get(k) == t["sup"] for k in names]); look = np.array([t["at3"][k] for k in names])
    v = dict(look=look, det=s[iou([t["det"]], box)[0].argmax(), :80], eye=eye, eye_kin=eye * kin, look_eye=look * eye, look_kin=look * kin, look_eye_kin=look * eye * kin, eye_big=eye * (s[:, :80] * ((box[:, 2:] - box[:, :2]).prod(1)[:, None] ** .5)).max(0))
    if arm == "elsewhere":
        far = np.flatnonzero(iou(box[iou([t["reg"][0][0]], box)[0].argmax()][None], box)[0] < .1); v[arm] = s[rng.choice(far), :80] if len(far) else look
    x = np.array(v[arm]); x[np.isin(KN, list(ban))] = -1; return names[int(x.argmax())]


ARMS = ("look", "look_eye", "look_kin", "look_eye_kin", "det", "eye", "eye_kin", "eye_big", "elsewhere"); W = [t for t in T if not t["right"] and t["reg"]]; R = {}
for t in W:
    d = D[t["src"], t["id"]]; n = collections.Counter(o for c in d["refs"] for o in set(metric.mentions(c))); ban = set(metric.mentions(d["draft"])); t["truth"] = {o for o, k in n.items() if k >= 2 and o not in ban and o in names}; t["choices"] = sum(p >= .5 and o not in ban and o in names and sup.get(o) == t["sup"] for o, p in d["eye"].items()); t["kin"] = {o for o in t["truth"] if sup.get(o) == t["sup"]}; t["names"] = {a: name(t, a) for a in ARMS}


def boot(ids, f, n=2000):
    u = np.unique(ids); pos = {i: np.flatnonzero(ids == i) for i in u}; return np.quantile([f(np.concatenate([pos[i] for i in rng.choice(u, len(u))])) for _ in range(n)], [.025, .975]).round(3).tolist()


for tag, S in (("humans name an unnamed sibling", [t for t in W if t["kin"]]), ("sibling, and the eye believes two or more unnamed siblings", [t for t in W if t["kin"] and t["choices"] >= 2]), ("humans name an unnamed object", [t for t in W if t["truth"]])):
    ids = np.array([t["id"] for t in S]); h = {a: np.array([t["names"][a] in (t["kin"] if "sibling" in tag else t["truth"]) for t in S], float) for a in ARMS}; R[tag] = dict(words=len(S), pictures=len(set(ids)), beam=sum(t["src"] == "beam" for t in S), **{a: round(float(v.mean()), 3) for a, v in h.items()}, **{f"{a} - {b}": [round(float((h[a] - h[b]).mean()), 3), *boot(ids, lambda k: (h[a] - h[b])[k].mean())] for a, b in (("look", "det"), ("look", "eye"), ("look", "eye_kin"), ("look_eye", "eye"), ("look_eye", "eye_kin"), ("look_kin", "eye_kin"), ("look_eye_kin", "eye_kin"), ("look", "elsewhere"))}); print(tag); [print("   ", k, v) for k, v in R[tag].items()]

lp, pools, ED = cache.load_json(EL.OUT / "edit_lp_fit.json"), cache.load_json(EL.OUT / "seeing_edits_fit.json")["pool"], Q.edited("fit"); memo = {}; parts = collections.defaultdict(lambda: np.zeros(4)); said = lambda t: memo.setdefault(t, frozenset(set(metric.mentions(t)) - {"orange"})); by = {(t["src"], t["id"], t["o"]): t for t in T if t["reg"]}; u, ids, used, texts = collections.defaultdict(list), [], collections.Counter(), {}
for src in SRC:
    keep = [k.split("|")[1] for k in ED if k.startswith(src + "|")]; cap = {a: {} for a in (*ARMS, "loop", "rank")}; dr = {i: C.words(D[src, i]["draft"]) for i in keep}; bel = cache.load_json(ROOT / "explore/learned/seeing_belief.json")
    for i in keep:
        v = ED[f"{src}|{i}"]; t = by.get((src, i, v["word"])); b = lambda o: D[src, i]["eye"][o]; pool = pools[i] | lp.get(i, {}); cap["loop"][i] = C.words(v["text"]["loop"]); cap["rank"][i] = Q.rank(dr[i], v["word"], v["edits"], pool, b, said)
        ok = [x for x in pool if x and x != dr[i] and v["word"] not in said(x) and not C.broken(x, dr[i]) and all(b(o) >= .5 for o in said(x))]
        for a in ARMS:
            n = name(t, a) if t else None; free = [x for x in ok if n in said(x)]; cap[a][i] = max(free, key=lambda x: pool[x]) if free else cap["rank"][i]; used[a] += bool(free)
    man = {i: coco.row(i) for i in keep}; ids += keep; texts |= {f"{src}|{i}": dict(draft=dr[i], word=ED[f"{src}|{i}"]["word"], **{a: cap[a][i] for a in cap}) for i in keep}
    for a, c in cap.items():
        m = ev(c, dr, man, metric); u[a] += C.utility(m).tolist(); u[a + "|cider"] += m[:, 0].tolist(); parts[a] += m[:, 7:11].sum(0)
ids = np.array(ids); u = {k: np.array(v) for k, v in u.items()}; R["selection"] = dict(doubted=len(ids), used=dict(used), U_points={a: round(float(u[a].sum()) / 9000, 3) for a in (*ARMS, "loop", "rank")}, removed_wrong_right_added_wrong_right={a: v.astype(int).tolist() for a, v in parts.items()}, CIDEr_of_doubted={a: round(float(u[a + "|cider"].mean()), 4) for a in (*ARMS, "loop", "rank")}, gaps={f"{a} - {b}": [round(float((u[a] - u[b]).sum()) / 9000, 3), *boot(ids, lambda k: (u[a] - u[b])[k].sum() / 9000)] for a, b in (("look", "loop"), ("look", "rank"), ("look", "det"), ("look", "eye"), ("look", "eye_kin"), ("look", "elsewhere"), ("look_eye", "eye"), ("look_eye", "eye_kin"), ("eye", "rank"), ("eye", "loop"))}, CIDEr_gaps={f"{a} - {b}": [round(float((u[a + "|cider"] - u[b + "|cider"]).mean()), 3), *boot(ids, lambda k: (u[a + "|cider"] - u[b + "|cider"])[k].mean())] for a, b in (("look", "rank"), ("eye", "rank"), ("rank", "loop"), ("look", "eye"))})
print("selection"); [print("   ", k, v) for k, v in R["selection"].items()]; cache.save_json(R, Path(__file__).parent / "meant.json"); cache.save_json(texts, TMP / "meant_texts.json")
k0 = 0
for s in SRC:
    n = sum(k.startswith(s + "|") for k in texts); R["selection"].setdefault("by_source", {})[s] = {f"{a} - rank": round(float((u[a] - u["rank"])[k0:k0 + n].sum()) / 3000, 2) for a in ("look", "eye", "det", "elsewhere")}; k0 += n
print(R["selection"]["by_source"]); cache.save_json(R, Path(__file__).parent / "meant.json")
