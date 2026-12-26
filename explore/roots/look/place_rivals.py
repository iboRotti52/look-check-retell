"""Candidate m: does the rewrite need Look's place? The same step from two rival places: the region eye's best box for the doubted word (det) and no enlargement at all (full).

    python explore/roots/look/place_rivals.py write [seconds]   # captioner only (BLIP base, 1 GB); stops after `seconds`, resumes -> place_rivals_texts.json
    python explore/roots/look/place_rivals.py score             # CPU -> place_rivals_result.json
The stored `re_look` of the first images is written again as a check of the code.
"""
import time

from base import *
import rank_edits as Q
import seeing_edits as E
import eye_law as EL

C, F = EL.C, Path(__file__).parent / "place_rivals_texts.json"


def detector():
    """The region eye's best proposal for a word, in any picture."""
    B = {}
    for n in range(3):
        q = np.load(config.CACHE / f"learned/probe_own_cocofit{n}.npz"); names = list(map(str, q["names"])); B |= {str(i): (b, s) for i, b, s in zip(q["ids"], q["box"].astype(np.float32), q["eye"].astype(np.float32))}

    def best(i, w):
        b, s = B[i]; ok = np.isfinite(s).all(1); b, s = b[ok], np.exp(s[ok]); return b[(s / s.sum(1, keepdims=True))[:, names.index(w)].argmax()].tolist()
    return best


def write(limit):
    import torch
    import named
    import zoomed as Z
    from lcr import claims, data
    from offlist_extract import named as noun, positions
    from lcr.captioner import Captioner
    _, D, _ = table(); best = detector(); ED = Q.edited("fit"); out = cache.load_json(F) if F.exists() else {}; todo = [k for k in ED if k not in out and ED[k]["edits"]["re_look"]]; print(len(out), "done,", len(todo), "left"); named.fetch([k.split("|")[1] for k in todo[:400]]); start = time.time()
    if not todo:
        return
    cap = Captioner(decoder_weights=str(config.CACHE / "ckpt/decoder_A.pt")); print("loaded", round(time.time() - start), "s on", cap.dev, flush=True)
    with torch.no_grad():
        for k in sorted(todo, key=lambda k: k.split("|")[1]):
            if time.time() - start > limit:
                break
            src, i = k.split("|"); w = ED[k]["word"]; dr = D[src, i]["draft"]; ws = claims.words(dr)
            with noun(ws[positions(metric, ws)[w]], w):
                keep = Z.locked(dr, w)
            im = data.load_image(i); full = Z.encode(cap, [im]).float(); pre = [cap.bos, *cap.tok(" ".join(keep).replace("tshirt", "t - shirt"), add_special_tokens=False)["input_ids"]]; view = dict(re_det=best(i, w))
            if len(out) < 8:
                view["check"] = ED[k]["box"]
            e = {n: Z.finish(cap, torch.cat([full, Z.encode(cap, [Z.crop(im, Z.square(np.asarray(b, float), im.size, Z.MARGIN))]).float()], 1), [pre])[0] for n, b in view.items()}; e["re_full"] = Z.finish(cap, full, [pre])[0]; "check" in e and print(e["check"] == ED[k]["edits"]["re_look"], e, "| stored", ED[k]["edits"]["re_look"]); out[k] = e
    cache.save_json(out, F); print(len(out), "done in", round(time.time() - start), "s")


def score():
    T, D, _ = table(); X, ED, pools = cache.load_json(F), Q.edited("fit"), cache.load_json(EL.OUT / "seeing_edits_fit.json")["pool"]; ev, memo, R, rng = EL.ev(), {}, {}, np.random.default_rng(415); said = lambda t: memo.setdefault(t, frozenset(set(metric.mentions(t)) - {"orange"})); step, loop, ids, S = collections.defaultdict(list), collections.defaultdict(list), [], []
    for src in SRC:
        keep = [k.split("|")[1] for k in X if k.startswith(src + "|")]; dr = {i: C.words(D[src, i]["draft"]) for i in keep}; man = {i: coco.row(i) for i in keep}; ids += keep; S += [src] * len(keep)
        for a, get in dict(look=lambda k: ED[k]["edits"]["re_look"], det=lambda k: X[k]["re_det"], full=lambda k: X[k]["re_full"], elsewhere=lambda k: ED[k]["edits"]["re_else"] or ED[k]["edits"]["re_look"]).items():
            one = {i: C.words(get(f"{src}|{i}")) or dr[i] for i in keep}; sysm = {i: E.repair(D[src, i]["draft"], dict(obj=ED[f"{src}|{i}"]["word"], cls=None), dict(ED[f"{src}|{i}"]["edits"], re_look=get(f"{src}|{i}")), pools[i], lambda o, i=i: D[src, i]["eye"][o], said, True) for i in keep}
            for box, c in ((step, one), (loop, sysm)):
                m = ev(c, dr, man, metric); box[a] += C.utility(m).tolist(); box[a + "|cider"] += m[:, 0].tolist()
    ids = np.array(ids); u = np.unique(ids); pos = {i: np.flatnonzero(ids == i) for i in u}; bs = [np.concatenate([pos[i] for i in rng.choice(u, len(u))]) for _ in range(4000)]
    for name, box in (("the rewrite alone, U points per caption", step), ("the whole system, U points per 100 captions", loop)):
        k = 1 if box is step else len(ids) / 9000; v = {a: np.array(x) for a, x in box.items()}; R[name] = dict(captions=len(ids), **{a: round(float(v[a].mean() * k), 2) for a in ("look", "det", "full", "elsewhere")}, CIDEr={a: round(float(v[a + "|cider"].mean()), 3) for a in ("look", "det", "full", "elsewhere")}, **{f"look - {a}": [round(float((v["look"] - v[a]).mean() * k), 3), *np.quantile([(v["look"] - v[a])[b].mean() * k for b in bs], [.025, .975]).round(3).tolist()] for a in ("det", "full", "elsewhere")}, beam={f"look - {a}": round(float((v["look"] - v[a])[np.array(S) == "beam"].sum() / 3000), 3) for a in ("det", "full", "elsewhere")}); print(name); [print("   ", q, z) for q, z in R[name].items()]
    cache.save_json(R, Path(__file__).parent / "place_rivals_result.json")


if __name__ == "__main__":
    write(float(sys.argv[2]) if len(sys.argv) > 2 else 1e9) if sys.argv[1] == "write" else score()
