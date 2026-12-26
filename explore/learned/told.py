"""The trained Retell is told what the thing is: does it write the name, and does it tell a right name from a false one? (protocol, "Eğitilmiş Retell'e doğru adı söylemek")

    python explore/learned/told.py write fit     # -> explore/combined/out/told_<split>.json
    python explore/learned/told.py score fit     # CPU -> told_result.json
"""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(HERE.parent / "cem"), str(HERE.parent / "zoom"), str(HERE.parent / "evidence"), str(ROOT), str(ROOT / "scripts")]
import gatekeeper as K  # noqa: E402
import law  # noqa: E402
import namer as M  # noqa: E402
from human_gate import coco_object  # noqa: E402
from lcr import cache, chair, coco, config, data, evidence, naming, pipeline, retell  # noqa: E402

C, OUT, ARMS = law.C, law.OUT, ("none", "told", "false")


def jobs(split, metric):
    """Doubted claims that the naming step renames, with the name, whether it is right, and a false name of the same kind."""
    namer, rng, J = M.Namer(split, metric), np.random.default_rng(415), []
    for src in ("beam", "n1", "n2") if split == "fit" else law.SOURCES:
        T, p, rows = (law.fit_beam(metric, K.gate()) if src == "beam" else law.doubts_fit(src, metric, K.gate())) if split == "fit" else law.doubts(src, metric, K.gate())
        for i, j in C.worst(T, p).items():
            c = T[j]["cls"]; text, new, q = namer(rows[i], c)
            if text and C.cascade(C.words(rows[i]["draft"]), c, dict(eye=text), ("eye",)) == text:
                h = coco.row(i); truth = metric.ground_truth(h["objects"], h["captions"]); word = coco_object(rows[i]["draft"], dict(cls=c), metric); pool = sorted(n for n in namer.names if n not in truth | {word, new, "orange", "person"} | set(metric.mentions(rows[i]["draft"])) and namer.kind.get(n) == namer.kind.get(new)) or sorted(n for n in namer.names if n not in truth | {word, new, "orange"})
                J.append(dict(key=f"{src}|{i}|{c}", id=i, cls=c, word=word, told=new, false=str(rng.choice(pool)), p=q, right_name=new in truth, claim_right=bool(T[j]["right"]), row=rows[i], eye=text))
    return J


def tell(recs, j, name):
    """The record of claim j says: not this, `name`. Everything else is endorsed, as in per_claim.py."""
    from per_claim import doubt_one
    out = doubt_one(recs, j); r = evidence.withdraw(recs[j]) if recs[j]["verdict"] != "contradicted" else recs[j]
    if name:
        high = max(r["tau_claim"], 0.) + 2.; r = dict(r, action="replace", alt=name, substitute=name, s_alt=high, regions=[dict(t, alt=name, s_alt=high) for t in r.get("regions", [])])
    else:
        r = dict(r, action="remove", alt="", substitute="", regions=[dict(t, alt="") for t in r.get("regions", [])])
    out[j] = r; return out


def write(split):
    import torch
    from per_claim import finish, locked
    from zoom import encode
    from lcr.captioner import Captioner
    from lcr.region_evidence import RegionChecker
    from lcr import check
    from region_probe import iou
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); J = jobs(split, metric); th = pipeline.thresholds(); cap = Captioner(decoder_weights=str(config.CACHE / "ckpt/decoder_A.pt")); path = retell.RetellPathway(cap.model).to(cap.dev).install(cap.model.text_decoder); retell.load_pathway_state(path, torch.load(config.CACHE / "ckpt/retell_ours_cemplus_lcr4_A.pt", map_location=cap.dev)).eval(); det, chk = check.Detector(), RegionChecker.load(); print(len(J), "claims", flush=True)
    emb = cap.model.text_decoder.get_input_embeddings().weight.detach(); extra = [n for n in sorted({q[k] for q in J for k in ("told", "false")}) if n not in retell.CLASS_INDEX]; table = path.encoder.class_table      # names outside our word list enter through the same frozen word embeddings
    for n in extra:
        retell.CLASS_INDEX[n] = len(table); table = torch.cat([table, emb[cap.tok(naming.WORD.get(n, n), add_special_tokens=False)["input_ids"]].mean(0, keepdim=True)])
    path.encoder.class_table = table; out = {}
    with torch.no_grad():
        for n, q in enumerate(J):
            im = data.load_image(q["id"]); full = encode(cap, [im]).float(); prop = det.proposals([im])[0]; box = np.asarray(prop["boxes"], np.float32); scores = check.score(prop, chk.queries); recs = evidence.records_for(q["row"], "ours", th); j = next(k for k, c in enumerate(q["row"]["claims"]) if c["cls"] == q["cls"])
            place = lambda t: dict(t, region=int(iou(np.asarray([t["box"]], np.float32), box)[0].argmax())) if t.get("region", -1) >= 0 else t; recs = [dict(place(r), regions=[place(t) for t in r.get("regions", [])]) if r.get("regions") else place(r) for r in recs]
            pre = [cap.bos, *cap.tok(" ".join(locked(q["row"]["draft"], q["cls"])).replace("tshirt", "t - shirt"), add_special_tokens=False)["input_ids"]]; e = {}
            for arm in ARMS:
                f = evidence.features(q["row"], "ours", th, prop, scores, override=tell(recs, j, q.get(arm, "")))[0]; path.set_evidence(retell.collate([f]).to(cap.dev)); e[arm] = cap.decode(cap.generate(full))[0]; e[f"{arm}_prefix"] = finish(cap, full, [pre])[0]
            path.set_evidence(None); out[q["key"]] = dict({k: v for k, v in q.items() if k != "row"}, draft=q["row"]["draft"], text=e)
            if n % 20 == 0:
                print(n, "/", len(J), flush=True); cache.save_json(out, OUT / f"told_{split}.json")
    cache.save_json(out, OUT / f"told_{split}.json"); print("done", len(out))


def score(split):
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair"); E = cache.load_json(OUT / f"told_{split}.json"); said = lambda t: set(metric.mentions(t)); Q = list(E.values()); _, g = np.unique([q["id"] for q in Q], return_inverse=True); w = np.random.default_rng(415).multinomial(g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), 4000)[:, g]; R = dict(claims=len(Q), right_names=sum(q["right_name"] for q in Q))
    ci = lambda v, m: [round(float(v[m].mean()), 3), *np.nanquantile((w @ (v * m)) / np.maximum(w @ m, 1e-9), [.025, .975]).round(3).tolist()]; ok = np.array([q["right_name"] for q in Q]); every = np.ones(len(Q), bool)
    for s in ("", "_prefix"):
        name = {a: np.array([q[k] in said(q["text"][a + s]) for q in Q], float) for a, k in (("told", "told"), ("false", "false"), ("none", "told"))}; keeps = {a: np.array([q["word"] in said(q["text"][a + s]) for q in Q], float) for a in ARMS}
        R["whole caption" if not s else "locked prefix"] = dict(writes_right_name=ci(name["told"], ok), writes_wrong_name_of_the_eye=ci(name["told"], ~ok) if (~ok).any() else None, writes_false_name=ci(name["false"], every), writes_it_untold=ci(name["none"], ok), right_minus_false=ci(name["told"] - name["false"], ok), right_minus_untold=ci(name["told"] - name["none"], ok), keeps_doubted_word={a: round(float(v.mean()), 3) for a, v in keeps.items()})
    D = {str(k): C.words(q["draft"]) for k, q in enumerate(Q)}; man = {str(k): coco.row(q["id"]) for k, q in enumerate(Q)}; caps = {"eye (one word)": [q["eye"] for q in Q], **{a + s: [q["text"][a + s] for q in Q] for s in ("", "_prefix") for a in ARMS}}
    for n, t in caps.items():
        u = C.utility(ev["score_captions"]({str(k): C.words(x) for k, x in enumerate(t)}, D, man, metric)) / 100; R.setdefault("U per edited caption", {})[n] = ci(u, every)
    [print(k, v) for k, v in R.items()]; cache.save_json(R, HERE / f"told_result_{split}.json")
    for q in Q[:14]:
        print("  ", "OK" if q["right_name"] else "NO", f"{q['word']}->{q['told']} (false {q['false']}) |", q["draft"], "| none:", q["text"]["none"], "| told:", q["text"]["told"], "| false:", q["text"]["false"], "| told_prefix:", q["text"]["told_prefix"])


if __name__ == "__main__":
    dict(write=write, score=score)[sys.argv[1]](sys.argv[2])
