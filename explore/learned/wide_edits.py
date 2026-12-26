"""Real edits of doubted people and off-list words (protocol, "geniş Check", question 2): the same three steps as for listed words.

    python explore/learned/wide_edits.py write      # GPU -> explore/combined/out/wide_edits.json
    python explore/learned/wide_edits.py score      # CPU -> wide_edits_result.json and the texts for the blind judge
"""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(HERE.parent / "zoom"), str(HERE.parent / "cem"), str(HERE.parent / "evidence"), str(ROOT), str(ROOT / "scripts")]
import retell as R  # noqa: E402
from lcr import cache, chair, coco, config, data  # noqa: E402

C, OUT = R.C, R.OUT


def write():
    import torch
    import zoomed as Z
    from offlist_extract import named, positions
    from lcr import claims, look, look_v4, subtract
    from lcr.region_evidence import candidates
    coco.register(); J = cache.load_json(OUT / "wide_jobs.json"); gate = cache.load_json(HERE.parent / "combined/gate_clean.json"); dst = OUT / "wide_edits.json"; out = cache.load_json(dst) if dst.exists() else {}; T = R.Teller(); X, cap = T.X, T.cap; rule = X.checker.bundle["look"]
    for n, q in enumerate(q for q in J if q["key"] not in out):
        im = data.load_image(q["id"]); full = Z.encode(cap, [im]); ws = claims.words(q["draft"]); at = positions(X.metric, ws)[q["word"]]; ids, mask = cap.encode_captions([q["draft"]]); ids = ids.to(cap.dev)
        with torch.no_grad():
            attn, _ = cap.cross_attention(full.float(), ids); prop = X.det.proposals([im])[0]
        words, pos = cap.word_alignment(ids[0]); m = look.smooth_map(look_v4.attention_map(attn[0], pos[at], int(mask.sum()) - 1, X.heads), X.sigma); top, _ = candidates(m, prop, "thing", rule); e = dict(re_look="", cut="")
        with named(ws[at], q["word"]):
            e["cut"] = subtract.subtract(q["draft"], q["word"], lambda t: subtract.fluency(cap, full.float(), t)) or ""
            if len(top):
                box = [float(v) for v in prop["boxes"][top[0]]]; view = Z.boxes(dict(id=q["id"], claims=[]), dict(cls=q["word"], rec_att=dict(regions=[dict(box=box)])), im.size, Z.MARGIN)[0]["look"]; z = Z.encode(cap, [Z.crop(im, Z.square(view, im.size, Z.MARGIN))])
                pre = [cap.bos, *cap.tok(" ".join(Z.locked(q["draft"], q["word"])).replace("tshirt", "t - shirt"), add_special_tokens=False)["input_ids"]]; e["re_look"] = Z.finish(cap, torch.cat([full, z], 1), [pre])[0]
        lp, claimed = T.pool(q["id"], q["own"], q["share"]); e["retell"] = R.choose(sorted(lp), claimed, C.words(q["draft"]), q["word"], T.said, lp, gate)["retell"]; out[q["key"]] = e
        if n % 20 == 0:
            print(n, "/", len(J), flush=True); cache.save_json(out, dst)
    cache.save_json(out, dst); print("done", len(out))


def edit(draft, word, e, said):
    """compare.cascade by the metric's words: our word list does not know these."""
    for k in ("re_look", "cut", "retell"):
        t = C.words(e.get(k) or "")
        if t and t != C.words(draft) and word not in said(t) and not C.broken(t, draft):
            return t
    return C.words(draft)


def score():
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair"); J, E = cache.load_json(OUT / "wide_jobs.json"), cache.load_json(OUT / "wide_edits.json"); said = lambda t: set(metric.mentions(t)); images = dict(fit=3000, dev=2000); res, texts, per = {}, {}, {}
    for split, src in sorted({tuple(q["key"].split("|")[:2]) for q in J}):
        Q = [q for q in J if q["key"].startswith(f"{split}|{src}|")]; base = {q["id"]: C.words(q["draft"]) for q in Q}; cap = {q["id"]: edit(q["draft"], q["word"], E[q["key"]], said) for q in Q}; m = ev["score_captions"](cap, base, {i: coco.row(i) for i in base}, metric); u = C.utility(m); s = m.sum(0)
        res[f"{split}|{src}"] = dict(doubted=len(Q), wrong=sum(not q["right"] for q in Q), U=float(u.sum() / images[split]), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])], by_kind={k: float(sum(x for x, q in zip(u, Q) if (q["word"] == "person") == (k == "person")) / images[split]) for k in ("person", "off")}); print(split, src, res[f"{split}|{src}"])
        for x, i in zip(u, base):
            per.setdefault((split, i), []).append(x / (3 if split == "fit" else 4))
        texts |= {f"{src}|{q['id']}": dict(draft=base[q["id"]], wide=cap[q["id"]]) for q in Q if split == "dev" and cap[q["id"]] != base[q["id"]]}
    for split, n in images.items():
        v = np.r_[[sum(x) for (p, _), x in per.items() if p == split], np.zeros(n)][:n]; b = np.random.default_rng(415).integers(0, n, (4000, n)); res[f"{split} mean"] = [float(v.mean()), *np.quantile(v[b].mean(1), [.025, .975]).round(3).tolist()]; print(split, "mean over drafts", res[f"{split} mean"])
    res["numbers pass"] = res["fit mean"][0] > 0 and res["dev mean"][0] >= 0 and res["dev|beam"]["U"] >= 0; print("passes:", res["numbers pass"]); cache.save_json(res, HERE / "wide_edits_result.json"); cache.save_json(texts, HERE / "wide_dev_texts.json")


if __name__ == "__main__":
    dict(write=write, score=score)[sys.argv[1]]()
