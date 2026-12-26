"""Real edits under the seeing Check (protocol, "Bakan göz"): Check is the eye alone, every COCO object is judged, one edit per image.

    python explore/learned/seeing_edits.py belief             # CPU -> seeing_belief.json, the two numbers of Check
    python explore/learned/seeing_edits.py jobs fit | dev     # CPU -> explore/combined/out/seeing_jobs_<split>.json
    python explore/learned/seeing_edits.py write fit | dev    # GPU -> explore/combined/out/seeing_edits_<split>.json
    python explore/learned/seeing_edits.py score fit | dev    # CPU -> seeing_edits.json and explore/combined/out/seeing_texts_<split>.json for the blind judge
"""
import runpy
import sys

import numpy as np

import seeing as S
from lcr import cache, chair, coco

law, C, G, OUT = S.law, S.C, S.G, S.law.OUT
SOURCES = dict(fit=("beam", "n1", "n2"), dev=law.SOURCES)


def fit_belief():
    """Ridge logistic regression of "the word is right" on the eye's logit, over every COCO object that the cocofit beam drafts name."""
    from eye_signals import shares
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); T, _ = S.claims_of("fit", "beam", metric, S.seen("fit"), shares("fit")); g = G.fit(np.array([[t["see"]] for t in T]), np.array([t["right"] for t in T]), np.zeros(len(T), int), [0]); f = lambda v: float(G.predict(g, np.array([[v]]))[0]); logit = lambda p: np.log(p / (1 - p))
    new = dict(w=float((logit(f(2.)) - logit(f(0.))) / 2), b=float(logit(f(0.))), fitted_on="cocofit beam, all COCO objects named by the drafts"); dst = S.HERE / "seeing_belief.json"; old = cache.load_json(dst) if dst.exists() else new; print(new, "| stored", old); assert abs(new["w"] - old["w"]) + abs(new["b"] - old["b"]) < 1e-6, "the stored numbers come from other data"; cache.save_json(new, dst)


def belief():
    """P(the object is in the image) from the eye alone; two frozen numbers, fitted on every COCO object that the cocofit beam drafts name."""
    g = cache.load_json(S.HERE / "seeing_belief.json"); return lambda v: float(1 / (1 + np.exp(-(g["w"] * v + g["b"]))))


def read(split):
    """{source: (claims, P of today's gate or 1, P of the eye, rows)}"""
    from eye_signals import shares
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); look, share, out, P = S.seen(split), shares(split), {}, belief()
    for src in SOURCES[split]:
        T, rows = S.claims_of(split, src, metric, look, share); out[src] = T, np.array([t["p"] for t in T]), np.array([P(t["see"]) for t in T]), rows
    return out, metric


def stored(split):
    """get(source, image, class) -> texts of today's edits or None."""
    from stack_edits import beam_fit
    told, W, X = law.told(split), cache.load_json(OUT / f"law_{split}.json"), cache.load_json(law.N.OUT / "named_texts.json"); old = {s: law.texts_beam_git(s) for s in ("beam", "git")} if split == "dev" else dict(beam=beam_fit(X))

    def get(src, i, c):
        key = f"{src}|{i}|{c}"
        try:
            t = W.get(key) or old[src](i, c)
        except KeyError:
            return None
        return dict(t, retell=told[key]) if key in told and t.get("re_look") is not None else None
    return get


def jobs(split):
    """Every doubted claim of today's or the new gate: the captions of its image are drawn again, texts are written where none are stored."""
    D, _ = read(split); get = stored(split); own, J = {r["id"]: r["draft"] for s in law.shards(split) for r in cache.load_json(law.P / f"A_{s}_lcr4.json")}, []
    for src, (T, p, q, rows) in D.items():
        a, b = C.worst(T, p), C.worst(T, q); tell = lambda w: [sum(not T[j]["right"] for j in w.values()), sum(T[j]["right"] for j in w.values())]; print(split, src, "doubted wrong/right: today", tell(a), "seeing", tell(b), {k: tell({i: j for i, j in b.items() if T[j]["kind"] == k}) for k in ("listed", "person", "off")})
        for i, j in b.items():
            t = T[j]; have = bool(t["cls"] and get(src, i, t["cls"])); J.append(dict(key=f"{split}|{src}|{i}|{t['cls'] or t['obj']}", id=i, draft=rows[i]["draft"], word=t["obj"], own=own[i], cls=t["cls"], have=have, claim=next(x for x in rows[i]["claims"] if x["cls"] == t["cls"]) if t["cls"] and not have else None))
    cache.save_json(J, OUT / f"seeing_jobs_{split}.json"); print(len(J), "claims on", len({q["id"] for q in J}), "images,", sum(not q["have"] for q in J), "without texts")


def write(split):
    """{"texts": {claim: {re_look, cut}}, "pool": {image: {caption: log-probability}}}; resumes."""
    import torch
    import retell as R
    import zoomed as Z
    from claim_features import SAMPLING
    from draws import log_prob
    from offlist_extract import named, positions
    from lcr import claims, data, look, look_v4, subtract
    from lcr.region_evidence import candidates
    J = cache.load_json(OUT / f"seeing_jobs_{split}.json"); dst = OUT / f"seeing_edits_{split}.json"; out = cache.load_json(dst) if dst.exists() else dict(texts={}, pool={}); T = R.Teller(); X, cap = T.X, T.cap; rule = X.checker.bundle["look"]
    with torch.no_grad():
        for n, q in enumerate(J):
            if (q["have"] or q["key"] in out["texts"]) and q["id"] in out["pool"]:
                continue
            im = data.load_image(q["id"]); full = Z.encode(cap, [im]).float()
            if q["id"] not in out["pool"]:                                # as retell.py draws them
                torch.manual_seed(R.seed(q["id"])); enc = full.repeat_interleave(R.DRAWS, 0); seq = cap.model.text_decoder.generate(input_ids=torch.full((R.DRAWS, 1), cap.bos, dtype=torch.long, device=cap.dev), encoder_hidden_states=enc, encoder_attention_mask=torch.ones(enc.shape[:2], dtype=torch.long, device=cap.dev), do_sample=True, max_new_tokens=30, min_new_tokens=5, eos_token_id=cap.sep, pad_token_id=cap.pad, **SAMPLING["n1"])
                texts = list(dict.fromkeys([q["own"], *cap.decode(seq)])); out["pool"][q["id"]] = {C.words(t): round(float(v), 4) for t, v in zip(texts, log_prob(cap, full, texts))}
            if not q["have"] and q["key"] not in out["texts"]:
                ws = claims.words(q["draft"]); pre = lambda w: [cap.bos, *cap.tok(claims.hyphen(" ".join(Z.locked(q["draft"], w))), add_special_tokens=False)["input_ids"]]; fluent = lambda t: subtract.fluency(cap, full, t); again = lambda view, ids: Z.finish(cap, torch.cat([full, Z.encode(cap, [Z.crop(im, Z.square(view, im.size, Z.MARGIN))]).float()], 1), [ids])[0]; shape = dict(id=q["id"], claims=[])
                if q["cls"]:
                    e = dict(re_look=again(Z.boxes(shape, q["claim"], im.size, Z.MARGIN)[0]["look"], pre(q["cls"])), cut=subtract.subtract(q["draft"], q["cls"], fluent) or "")
                else:                                                     # a word outside our list: Look reads its place now
                    at = positions(X.metric, ws)[q["word"]]; ids, mask = cap.encode_captions([q["draft"]]); ids = ids.to(cap.dev); attn, _ = cap.cross_attention(full, ids); prop = X.det.proposals([im])[0]; _, pos = cap.word_alignment(ids[0]); m = look.smooth_map(look_v4.attention_map(attn[0], pos[at], int(mask.sum()) - 1, X.heads), X.sigma); top, _ = candidates(m, prop, "thing", rule)
                    with named(ws[at], q["word"]):
                        e = dict(re_look="", cut=subtract.subtract(q["draft"], q["word"], fluent) or "")
                        if len(top):
                            e["re_look"] = again(Z.boxes(shape, dict(cls=q["word"], rec_att=dict(regions=[dict(box=[float(v) for v in prop["boxes"][top[0]]])])), im.size, Z.MARGIN)[0]["look"], pre(q["word"]))
                out["texts"][q["key"]] = e
            if n % 40 == 0:
                print(n, "/", len(J), flush=True); cache.save_json(out, dst)
    cache.save_json(out, dst); print("done", len(out["texts"]), len(out["pool"]))


def repair(draft, t, e, pool, B, said, loop, first="re_look"):
    """The first edit that drops the doubted word. loop: and in which every object is believed. B(object) = P(in the image)."""
    import retell as R
    home, w = C.words(draft), t["obj"]; good = lambda x: all(B(o) >= .5 for o in said(x)); P = {o: B(o) for x in pool for o in said(x)} | {w: 0.}; ok = [x for x in pool if not C.broken(x, home)]; steps = [C.words(e.get(first) or ""), C.words(e.get("cut") or ""), R.consistent(ok, P, home, said, pool)]
    fits = lambda x: x and x != home and w not in said(x) and not C.broken(x, home) and (not t["cls"] or t["cls"] not in {c.cls for c in C.claims.extract(x)}); usable = [x for x in steps if fits(x)]
    return next((x for x in usable if good(x)), usable[0] if usable else home) if loop else usable[0] if usable else home


def score(split):
    D, metric = read(split); get, new = stored(split), cache.load_json(OUT / f"seeing_edits_{split}.json"); ev = runpy.run_path(str(S.ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair"); memo = {}; said = lambda t: memo.setdefault(t, frozenset(set(metric.mentions(t)) - {"orange"})); P, look, R, diff, texts = belief(), S.seen(split), {}, {}, {}; ARMS = ("today", "eye", "loop"); written = {src: {(i, c): v["plus_look"] for s in law.shards(split) for i, x in cache.load_json(OUT / f"zoomed_{s}{law.SUFFIX[src]}.json").items() for c, v in x.items() if v.get("plus_look")} for src in (("beam",) if split == "fit" else ("beam", "git"))}
    for src, (T, p, q, rows) in D.items():
        drafts, cap = {i: C.words(r["draft"]) for i, r in rows.items()}, {}
        cap["today"] = drafts | {i: C.words(C.cascade(drafts[i], T[j]["cls"], get(src, i, T[j]["cls"]), law.STEPS)) for i, j in C.worst(T, p).items()}
        for arm in ("eye", "loop"):
            cap[arm] = dict(drafts)
            for i, j in C.worst(T, q).items():
                e = new["texts"].get(f"{split}|{src}|{i}|{T[j]['cls'] or T[j]['obj']}") or get(src, i, T[j]["cls"]); cap[arm][i] = repair(rows[i]["draft"], T[j], e, new["pool"][i], lambda o, i=i: P(look[i, o]), said, arm == "loop")
        if src in written:                                                # the trained Retell with the same doubt, on the drafts it has texts for; words it has no record of take the steps of `loop`
            cap["trained"] = dict(cap["loop"])
            for i, j in C.worst(T, q).items():
                w = written[src].get((i, T[j]["cls"]))
                if w:
                    e = new["texts"].get(f"{split}|{src}|{i}|{T[j]['cls']}") or get(src, i, T[j]["cls"]); cap["trained"][i] = repair(rows[i]["draft"], T[j], dict(e, trained=w), new["pool"][i], lambda o, i=i: P(look[i, o]), said, True, "trained")
        man = {i: coco.row(i) for i in drafts}; M = {n: ev["score_captions"](c, drafts, man, metric) for n, c in cap.items()}; u = {n: C.utility(m) for n, m in M.items()}
        for n, m in M.items():
            s = m.sum(0); R[f"{src}|{n}"] = dict(U=round(float(u[n].mean()), 3), changed=int(s[6]), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])], CHAIR_i=round(float(100 * s[2] / s[1]), 2), CIDEr=round(float(m[:, 0].mean()), 4)); print(split, src, n, R[f"{src}|{n}"])
        if "trained" in u:
            d = u["loop"] - u["trained"]; b = np.random.default_rng(415).integers(0, len(d), (4000, len(d))); R[f"{src}|loop - trained"] = [round(float(d.mean()), 3), *np.quantile(d[b].mean(1), [.025, .975]).round(3).tolist()]; print(src, "loop - trained Retell:", R[f"{src}|loop - trained"])
        for i, *d in zip(drafts, *(u[n] for n in ARMS)):
            diff.setdefault(i, []).append(d)
        texts |= {f"{src}|{i}": dict(draft=drafts[i], **{n: cap[n][i] for n in cap}) for i in drafts if len({cap[n][i] for n in ARMS}) > 1}
    v = np.array([np.mean(x, 0) for x in diff.values()]); b = np.random.default_rng(415).integers(0, len(v), (4000, len(v))); gap = lambda a, c: (lambda d: [round(float(d.mean()), 3), *np.quantile(d[b].mean(1), [.025, .975]).round(3).tolist()])(v[:, ARMS.index(a)] - v[:, ARMS.index(c)])
    R["differences"] = {f"{a} - {c}": gap(a, c) for a, c in (("eye", "today"), ("loop", "today"), ("loop", "eye"))}; print("real U, mean over sources:", R["differences"], "|", len(texts), "captions differ"); dst = S.HERE / "seeing_edits.json"; cache.save_json((cache.load_json(dst) if dst.exists() else {}) | {split: R}, dst); cache.save_json(texts, OUT / f"seeing_texts_{split}.json")


if __name__ == "__main__":
    coco.register(); fit_belief() if sys.argv[1] == "belief" else dict(jobs=jobs, write=write, score=score)[sys.argv[1]](sys.argv[2])
