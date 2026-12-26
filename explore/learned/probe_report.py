"""Does "Look finds the place, a trained eye names it, Retell writes the name" work? (protocol, "Düz mantık zinciri" and the outside view). CPU, after region_probe.py apply.

    python explore/learned/probe_report.py fit | dev      # -> probe_report.json
Both eyes and all places use the same 100 proposals of an image. Eyes: `zero` = OWLv2 text queries minus the mean over images, `eye` = linear classifier on COCO train2014 boxes.
Places: look = Look's first box; look3 = its three boxes weighted by attention; det = the zero-shot query of the claimed word, any size; eyebox = the trained eye's best box for the word;
elsewhere = a random box off Look's; oracle = the proposal that covers a human box of the misnamed kind best (naming only).
"""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(HERE.parent / "evidence"), str(ROOT), str(ROOT / "scripts")]
import gatekeeper as K  # noqa: E402
import law  # noqa: E402
from human_gate import coco_object  # noqa: E402
from look_referent import human_boxes  # noqa: E402
from offlist_extract import positions  # noqa: E402
from region_probe import iou  # noqa: E402
from wide_decide import auc_gap, oof  # noqa: E402
from lcr import cache, chair, claims, coco, config, naming  # noqa: E402

G, N, C, D = law.G, law.N, law.C, config.CACHE / "learned"
PLACES, EYES = ("look", "look3", "det", "eyebox", "elsewhere", "oracle"), ("zero", "eye")


def eyes(split):
    Z = [np.load(D / f"probe_own_{s}.npz") for s in (law.shards(split) if isinstance(split, str) else split)]; names = list(map(str, Z[0]["names"])); cat = lambda k: np.concatenate([z[k] for z in Z]).astype(np.float32); ids = np.concatenate([z["ids"] for z in Z]); zero = cat("zero"); top = np.where(np.isfinite(zero), zero, -np.inf).max(1); f = D / "eye_centre.npy"; split == "fit" and np.save(f, top.mean(0)); centre = np.load(f)          # the centres of the zero-shot queries come from cocofit only
    return names, {i: k for k, i in enumerate(ids)}, cat("box"), dict(eye=cat("eye")[:, :, :-1], zero=zero - centre), (top - centre)


def swap(draft, word, new, metric):
    """The draft with only the doubted noun replaced."""
    ws = claims.words(draft); at = positions(metric, ws).get(word)
    if at is None:
        return ""
    two = at > 0 and " ".join(ws[at - 1:at + 1]) in metric.double; ws = ws[:at - 1] + ws[at:] if two else ws; at -= two; return " ".join(naming.prefix(ws, at, new) + ws[at + 1:])


def view(S, box, place, reg, k, rng, human):
    """Scores of all names at one place. S: boxes x names; reg: Look's boxes and weights; k: index of the claimed word."""
    ok = np.isfinite(S["eye"]).all(1); B = box[ok]; at = lambda b: int(iou(np.asarray([b], np.float32), B)[0].argmax()); first = at(reg[0][0])
    if place == "look":
        g = [first]
    elif place == "look3":
        g = [at(b) for b, _ in reg]
    elif place in ("det", "eyebox"):
        g = [int(S["zero" if place == "det" else "eye"][ok][:, k].argmax())]
    elif place == "elsewhere":
        far = np.flatnonzero(iou(B[first:first + 1], B)[0] < .1); g = [int(rng.choice(far)) if len(far) else first]
    else:
        O = iou(np.asarray(human, np.float32), B); g = [int(np.unravel_index(O.argmax(), O.shape)[1])]
    w = np.array([w for _, w in reg]) if place == "look3" else np.ones(1); w = w / w.sum(); return dict(box=B[g[0]], zero=(w[:, None] * S["zero"][ok][g]).sum(0), eye=np.log((w[:, None] * np.exp(S["eye"][ok][g])).sum(0) + 1e-12))


def other(s, names, word):
    """The best name that is not the claimed one."""
    return next(names[k] for k in np.argsort(-s) if names[k] not in (word, "orange"))


def main(split):
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair"); names, row_of, box, S, top = eyes(split); rng = np.random.default_rng(415); R = {}
    T, p, rows = law.fit_beam(metric, K.gate()) if split == "fit" else law.doubts("beam", metric, K.gate()); y = np.array([t["right"] for t in T]); word = [coco_object(rows[t["id"]]["draft"], dict(cls=t["cls"]), metric) for t in T]; img = [t["id"] for t in T]; drafts = {i: C.words(r["draft"]) for i, r in rows.items()}; H, sup, _ = human_boxes(metric); V, kin, every = {}, {}, {}
    for j, t in enumerate(T):
        claim = next(c for c in rows[t["id"]]["claims"] if c["cls"] == t["cls"]); reg = [(g["box"], g.get("attention_weight", 1.)) for g in claim["rec_att"].get("regions") or []]; n = row_of[t["id"]]; hb = [(o, b) for o, s, b in H[coco.row(t["id"])["image_id"]] if o != word[j] and s == sup.get(word[j])]; kin[j] = {o for o, _ in hb}; every[j] = H[coco.row(t["id"])["image_id"]]
        if reg:
            V[j] = {q: view({e: S[e][n] for e in EYES}, box[n], q, reg, names.index(word[j]), rng, [b for _, b in hb]) for q in PLACES if q != "oracle" or hb}
    # 1. naming: wrong words with a human box of a sibling kind; right = the name of such a sibling
    J = [j for j in V if not y[j] and kin[j]]; ids, g = np.unique([img[j] for j in J], return_inverse=True); w = np.random.default_rng(415).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 4000)[:, g]; hit = {(q, e): np.array([other(V[j][q][e], names, word[j]) in kin[j] for j in J], float) for q in PLACES for e in EYES}
    R["naming"] = dict(claims=len(J), **{f"{q}/{e}": round(float(v.mean()), 3) for (q, e), v in hit.items()}); gap = lambda a, b: [round(float((hit[a] - hit[b]).mean()), 3), *np.quantile((w @ (hit[a] - hit[b])) / w.sum(1), [.025, .975]).round(3).tolist()]
    R["naming gaps"] = {f"{q}: eye - zero": gap((q, "eye"), (q, "zero")) for q in PLACES} | {f"eye: {a} - {b}": gap((a, "eye"), (b, "eye")) for a, b in (("look", "det"), ("look", "eyebox"), ("look", "elsewhere"), ("look3", "look"), ("look3", "det"))}
    joint = {}                                                            # the name must be that of a human box which the chosen box covers
    for q in PLACES:
        for e in EYES:
            joint[f"{q}/{e}"] = round(float(np.mean([other(V[j][q][e], names, word[j]) in {o for (o, _, b), v in zip(every[j], iou(V[j][q]["box"][None].astype(np.float32), np.array([b for _, _, b in every[j]], np.float32))[0]) if v >= .5} for j in J])), 3)
    R["name of the covered human box"] = joint; reach = [max(iou(box[row_of[img[j]]], np.array([b for o, _, b in every[j] if o in kin[j]], np.float32)).max(0)) >= .5 for j in J]; R["a proposal covers the sibling"] = round(float(np.mean(reach)), 3); print("place and name on the same human box:", joint, "| proposals reach the sibling:", R["a proposal covers the sibling"])
    print("the right sibling name, among 78:"); [print("  ", k, v) for k, v in {**R["naming"], **R["naming gaps"]}.items()]
    # 2. Check: presence in the image and the claimed word against its best rival at a place
    k = [names.index(o) for o in word]; f = dict(zero_image=np.array([top[row_of[i]][a] for i, a in zip(img, k)]), eye_image=np.array([S["eye"][row_of[i]][:, a].max() for i, a in zip(img, k)])); rival = lambda s, a: s[a] - np.max(np.delete(s, a))
    for q in ("look", "look3", "det", "eyebox", "elsewhere"):
        f[f"eye_{q}"] = np.array([rival(V[j][q]["eye"], k[j]) if j in V else 0. for j in range(len(T))])
    base = np.array([[t["margin"], t["share"], np.nan_to_num(t["learned"])] for t in T]); one = np.ones(len(y)); ref = np.mean([oof(base, y, img, s) for s in range(10)], 0); R["check"] = {n: round(float(G.second.auc(v, y, one)), 4) for n, v in f.items()} | {"gate today": round(float(G.second.auc(ref, y, one)), 4)}
    for n, cols in dict(eye_image=("eye_image",), eye_look3=("eye_look3",), eye_image_look3=("eye_image", "eye_look3"), eye_image_eyebox=("eye_image", "eye_eyebox"), eye_image_elsewhere=("eye_image", "eye_elsewhere")).items():
        q = np.mean([oof(np.c_[base, *(f[c] for c in cols)], y, img, s) for s in range(10)], 0); R["check"][f"gate + {n}"] = [round(float(G.second.auc(q, y, one)), 4), *auc_gap(ref, q, y, img, 1000)]
    print("Check, AUROC:"); [print("  ", a, b) for a, b in R["check"].items()]
    # 3. the chain on doubted words, against today's edits
    told, W, X = law.told(split), cache.load_json(law.OUT / f"law_{split}.json"), cache.load_json(law.N.OUT / "named_texts.json"); old = law.texts_beam_git("beam") if split == "dev" else None; cut = {(i, c): v["text"].get("cut") for n in law.L.names("fit") for i, q in cache.load_json(HERE.parent / "zoom/out" / f"zoom_{n}.json").items() for c, v in q.items()} if split == "fit" else {}

    def today(i, c):
        t = W.get(f"beam|{i}|{c}") or (old(i, c) if old else dict(re_look=X[f"fit|{i}|{c}"]["re_look"], cut=cut.get((i, c)))); return C.words(C.cascade(drafts[i], c, dict(t, retell=told.get(f"beam|{i}|{c}")), law.STEPS))
    for gate, prob in (("real", p), ("perfect", np.where(y, 1., p / 2))):
        R[f"chain, {gate} gate"] = chain(split, gate, prob, T, y, p, word, k, V, names, rows, drafts, today, metric, ev)
    dst = HERE / "probe_report.json"; cache.save_json((cache.load_json(dst) if dst.exists() else {}) | {split: R}, dst)


def chain(split, gate, prob, T, y, p, word, k, V, names, rows, drafts, today, metric, ev):
    todo = C.worst(T, prob); lost = []
    base = {}
    for i, j in list(todo.items()):
        try:
            base[i] = today(i, T[j]["cls"])
        except KeyError:                                                 # a wrong claim that today's gate believes has no stored edits
            lost.append(i); todo.pop(i)
    caps, used, shown = {"today": base}, {}, []
    for q in ("look", "look3", "det", "eyebox", "elsewhere"):
        caps[q], used[q] = dict(caps["today"]), 0
        for i, j in todo.items():
            if j in V:
                s = np.exp(V[j][q]["eye"]); a = other(V[j][q]["eye"], names, word[j]); pa = float(s[names.index(a)]); t = swap(rows[i]["draft"], word[j], a, metric) if pa >= .5 and pa > s[k[j]] and a not in metric.mentions(rows[i]["draft"]) else ""
                if t:
                    caps[q][i] = C.words(t); used[q] += 1; q == "look3" and shown.append((("W" if not y[j] else "R"), word[j], a, round(pa, 2), drafts[i], C.words(t), caps["today"][i]))
    if gate == "real":                                                   # input of the blind judge: judge_distinct.py make chain_<split> <file> draft today chain
        cache.save_json({f"beam|{i}": dict(draft=drafts[i], today=caps["today"][i], chain=caps["look3"][i]) for i in todo}, law.OUT / f"chain_texts_{split}.json")
    man = {i: coco.row(i) for i in todo}; U = {n: C.utility(ev["score_captions"](v, {i: drafts[i] for i in v}, man, metric)) / len(drafts) for n, v in caps.items()}; w = np.random.default_rng(415).multinomial(len(todo), np.full(len(todo), 1 / len(todo)), 4000)
    out = dict(doubted=len(todo), without_edits=len(lost), named=used, U={n: round(float(u.sum()), 3) for n, u in U.items()}, **{f"{a} - {b}": [round(float((U[a] - U[b]).sum()), 3), *np.quantile(w @ (U[a] - U[b]), [.025, .975]).round(3).tolist()] for a, b in (("look", "today"), ("look3", "today"), ("look3", "det"), ("look3", "elsewhere"))}); print("chain,", gate, "gate:"); [print("  ", a, b) for a, b in out.items()]
    for x in shown if gate == "real" else ():
        print("  ", *x[:4], "|", x[4], "=>", x[5], "| today:", x[6])
    return out


if __name__ == "__main__":
    main(sys.argv[1])
