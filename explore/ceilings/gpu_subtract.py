"""LCR-S, 'subtract only': the captioner may take the distrusted word out, never write a new one. GPU, under a minute of generation-free scoring.

    python explore/ceilings/gpu_subtract.py --split B_cal        # needs the same files as scripts/53 guided

Gate: S4 contradicts the claim, P(supported) < 0.5 (results/retell_trust.json), and it is not a 'stuff' class.
Edit: every contiguous span that contains the word is a candidate deletion; the frozen captioner scores each shortened
sentence on the image (mean log-prob per token, end token included). Among candidates within DELTA nats/token of the best,
keep the one that loses the fewest other claims, then the fewest words. S4 substitutes are used only with --replace.
DELTA was fixed before any run. No new noun can enter, so no new object error can enter.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from lcr import claims, config, guided, trust
from lcr.region_evidence import partition
ap = argparse.ArgumentParser(); ap.add_argument("--split", default="B_cal", choices=["B_cal", "validation"])
ap.add_argument("--replace", action="store_true"); ap.add_argument("--allow-stuff", action="store_true"); ap.add_argument("--no-trust", action="store_true")
ap.add_argument("--dry", action="store_true", help="no model: list candidates only"); a = ap.parse_args()
DELTA, MIN_WORDS = 0.25, 3
P = config.CACHE / "pipeline"; J = lambda p: json.load(open(p))
rows = [r for r in J(P / "A_B_lcr4.json") if partition(r["id"]) == "cal"] if a.split == "B_cal" else J(P / "A_validation_lcr4.json")
sig = J(P / ("A_B_look4_capsig.json" if a.split == "B_cal" else "A_validation_look4_capsig.json")); TM = J(config.RESULTS / "retell_trust.json")

def flagged(r):
    v = r if a.no_trust else trust.arbitrate(r, sig[r["id"]], TM)
    return [c for c in guided.contradicted(v) if a.allow_stuff or c["kind"] != "stuff"]

def spans(text, cls):
    ws = claims.words(text); at = next((c.index for c in claims.extract(text) if c.cls == cls), None)
    if at is None: return []
    out = {}
    for s in range(at + 1):
        for e in range(at + 1, len(ws) + 1):
            left = ws[:s] + ws[e:]
            if len(left) < MIN_WORDS or any(c.cls == cls for c in claims.extract_from_words(left)): continue
            t = " ".join(left); out[t] = min(out.get(t, 99), e - s)
    return list(out.items())

cap = blip = None
if not a.dry:
    import torch
    from lcr import cache
    from lcr.captioner import Captioner
    cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt")); blip = cache.open_blip("train" if a.split == "B_cal" else a.split)
def score(i, texts):
    if a.dry: return np.zeros(len(texts))
    import torch
    e = torch.from_numpy(np.array(blip[int(i.split("_")[1])])).float().to(cap.dev); out = []
    for s in range(0, len(texts), 64):
        b = [t.replace("tshirt", "t - shirt") + " ." for t in texts[s:s + 64]]          # drafts end with a full stop
        ids, m = cap.encode_captions(b); ids, m = ids.to(cap.dev), m.to(cap.dev)
        with torch.no_grad(): lp = torch.log_softmax(cap.decoder_forward(ids, m, e.expand(len(b), -1, -1)).logits.float(), -1)
        g = lp[:, :-1].gather(2, ids[:, 1:, None])[..., 0] * m[:, 1:]
        out += (g.sum(1) / m[:, 1:].sum(1)).tolist()
    return np.array(out)

caps, log = {}, []
for r in rows:
    t = r["draft"]
    for c in flagged(r):
        if c["rec_att"]["action"] == "replace":
            if a.replace:
                ws = claims.words(t); k = next((x for x in claims.extract(t) if x.cls == c["cls"]), None)
                if k: w = guided.substitute_word(k.word, c["rec_att"]["substitute"]); ws[:k.index] = guided.article(ws[:k.index], w); ws[k.index] = w; t = " ".join(ws)
                continue
        S = spans(t, c["cls"])
        if not S: continue
        lp = score(r["id"], [x for x, _ in S]); own = {x.cls for x in claims.extract(t)} - {c["cls"]}
        near = [j for j in range(len(S)) if lp[j] >= lp.max() - DELTA]
        j = min(near, key=lambda j: (len(own - {x.cls for x in claims.extract(S[j][0])}), S[j][1], -lp[j]))
        log.append(dict(id=r["id"], cls=c["cls"], before=t, after=S[j][0], lp=float(lp[j]), n=len(S))); t = S[j][0]
    caps[r["id"]] = t
o = Path(__file__).parent / "out"; o.mkdir(exist_ok=True); name = "LCR-S" + ("+rep" if a.replace else "") + ("+stuff" if a.allow_stuff else "") + ("_notrust" if a.no_trust else "") + ("_DRY" if a.dry else "")
json.dump(dict(system=name, split=a.split, captions=caps, log=log), open(o / f"{a.split}_{name}.json", "w"), indent=0)
print(name, "images", len(rows), "edited", len({x["id"] for x in log}), "mean candidates", np.mean([x["n"] for x in log]) if log else 0)
for x in log: print(f"  [{x['cls']}] {x['before']} => {x['after']}")
