"""Pilot of amendment 2 on B_fit: all five arms as a system would use them (each falls back to the cut)."""
import json
import time

import numpy as np

import inplace as ip
from decide import apply
from rewrite import prefix, regenerate
from zoom import OUT, P, boxes, cache, claims, config, crop, data, encode, square, subtract, torch, trust
from lcr.captioner import Captioner

rows = {r["id"]: r for r in cache.load_json(P / "A_B_lcr4.json")}; sig = cache.load_json(P / "A_B_look4_capsig.json"); cons = cache.load_json(P / "A_B_look4_cons.json")
old = [dict(id=d["id"], cls=d["cls"], set="judged") for d in cache.load_json(OUT / "rewrite_1.2.json")]
seen = {(x["id"], x["cls"]) for x in cache.load_json(OUT / "ai_labels.json")} | {(k["id"], k["cls"]) for k in cache.load_json(OUT.parents[1] / "ceilings/audit_key.json")}
from lcr.region_evidence import partition
belief = cache.load_json(config.RESULTS / "retell_belief.json")["belief"]; pool = []
for r in rows.values():
    if partition(r["id"]) != "fit":
        continue
    for c in r["claims"]:
        if subtract.eligible(c, sig[r["id"]]) and c["rec_att"].get("regions") and (r["id"], c["cls"]) not in seen and not c["in_refs"]:
            if trust.p_supported(belief, subtract.belief_features(c, sig[r["id"]], cons[r["id"]]["sample"])) < .5:
                pool.append(dict(id=r["id"], cls=c["cls"], set="fresh"))
fresh = [pool[j] for j in np.random.default_rng(config.SEED + 1).choice(len(pool), 40, replace=False)]; print("fresh pool", len(pool))
cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt")); mm = cache.open_blip("train"); out, t0 = [], time.time()
for x in old + fresh:
    r = rows[x["id"]]; c = next(c for c in r["claims"] if c["cls"] == x["cls"]); im = data.load_image(r["id"])
    full = torch.from_numpy(np.array(mm[data.parse_id(r["id"])[1]])).float().to(cap.dev); bx, _ = boxes(r, c, im.size, 1.2)
    views = [v for v in ("look", "ctrl", "det") if v in bx]
    E = torch.stack([torch.cat([full, s]) for s in encode(cap, [crop(im, square(bx[v], im.size, 1.2)) for v in views])])
    text = {"cut": subtract.subtract(r["draft"], x["cls"], lambda t: subtract.fluency(cap, full, t))}; text["re_look"] = regenerate(cap, E[:1], prefix(r["draft"], x["cls"]))[0]
    ws = claims.words(r["draft"]); span = ip.slot(ws, x["cls"]); B = ip.beams(cap, E, [ws[:span[0]]] * len(views)) if span else [[]] * len(views)
    for v, e, b in zip(views, E, B):
        text["in_" + v] = ip.choose(r["draft"], x["cls"], text["cut"], b, lambda t: subtract.fluency(cap, e, t))
    final = dict(cut=apply(r["draft"], x["cls"], text, None), re_look=apply(r["draft"], x["cls"], text, "re_look"))
    final.update({k: apply(r["draft"], x["cls"], text, k) for k in text if k.startswith("in_")}); final.setdefault("in_det", final["cut"])
    out.append(dict(x, word=c["word"], draft=r["draft"], final=final, beams=dict(zip(views, B)), slot=span)); json.dump(out, open(OUT / "pilot_in.json", "w"), indent=0)
    if len(out) % 20 == 0:
        print(len(out), f"{time.time() - t0:.0f} s", flush=True); torch.mps.empty_cache()
print("DONE", len(out))
