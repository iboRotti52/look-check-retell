"""Mac pilot on B_fit, tests P and N of PLAN.md: run the probes in resumable chunks.

    python explore/zoom/pilot.py P 1.2 | P 2.0 | N <margin> [--minutes 5]
"""
import argparse
import pickle
import time

from zoom import OUT, P, Vocabulary, cache, claims, config, data, np, probe, subtract, torch
from lcr.captioner import Captioner
from lcr.region_evidence import partition

ap = argparse.ArgumentParser(); ap.add_argument("test", choices="PN"); ap.add_argument("margin", type=float); ap.add_argument("--minutes", type=float, default=8)
a = ap.parse_args()
rows = {r["id"]: r for r in cache.load_json(P / "A_B_lcr4.json") if partition(r["id"]) == "fit"}
sig = cache.load_json(P / "A_B_look4_capsig.json")
claim = lambda i, k: next(c for c in rows[i]["claims"] if c["cls"] == k)
if a.test == "P":
    ok = []
    for i, r in rows.items():
        refs = [claims.reference_classes([t]) for t in data.references(i)]
        for c in r["claims"]:
            if subtract.eligible(c, sig[i]) and c["rec_att"].get("regions") and sum(c["cls"] in s for s in refs) >= 3 and c["rec_att"]["action"] == "keep":
                ok.append((i, c["cls"]))
    todo = [ok[j] for j in np.random.default_rng(config.SEED).choice(len(ok), 300, replace=False)]
else:
    lab = [(x["id"], x["cls"]) for x in cache.load_json(OUT / "ai_labels.json")]
    todo = list(dict.fromkeys(lab + [(x["id"], x["cls"]) for x in cache.load_json(OUT / "judge_key.json")["proxy"]]))
    todo = [t for t in todo if claim(*t)["rec_att"].get("regions")]
path = OUT / f"pilot_{a.test}_{a.margin}.pkl"
done = pickle.load(open(path, "rb")) if path.exists() else []
have = {(d["id"], d["cls"]) for d in done}; todo = [t for t in todo if t not in have]
cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt")); voc = Vocabulary(cap); mm = cache.open_blip("train"); t0 = time.time()
for s in range(0, len(todo), 8):
    if time.time() - t0 > 60 * a.minutes:
        break
    items = [(rows[i], claim(i, k), data.load_image(i), torch.from_numpy(np.array(mm[data.parse_id(i)[1]])).float().to(cap.dev)) for i, k in todo[s:s + 8]]
    done += probe(cap, voc, items, a.margin, whole=True)
    pickle.dump(done, open(path, "wb"))
    if cap.dev.type == "mps":
        torch.mps.empty_cache()
    if s % 80 == 0:
        print(a.test, a.margin, s + len(items), "/", len(todo), f"{time.time() - t0:.0f} s", flush=True)
print("DONE" if len(done) == len(have) + len(todo) else "PARTIAL", len(done))
