"""Does the S4 'false evidence' condition change what the pathway receives? Real records, no network."""
import sys, collections; sys.path[:0] = [".", "scripts"]
import numpy as np
from lcr import cache, claims, config, data, evidence, pipeline
from lcr.region_evidence import partition
from lcr.vocab import CLASSES, KIND
rows = [r for r in cache.load_json(config.CACHE / "pipeline/A_B_lcr4.json") if partition(r["id"]) == "cal"]
prop = dict(embeds=np.zeros((400, 512), np.float32)); rng = np.random.default_rng(0)
key = lambda f: [(t.claim, t.alt, t.substitute, t.type_id, t.action, t.scalars.tobytes()) for t in f]
n = collections.Counter(); regv = collections.Counter(); touched = {"replace": 0, "remove": 0}; alt_kept = 0
for r in rows:
    present = claims.reference_classes(data.references(r["id"]))
    absent = [c for c in CLASSES if c not in present and KIND[c] == "thing"]
    real = evidence.records_for(r, "ours", {}) if False else [pipeline.finalise(c["rec_att"], {}) for c in r["claims"]]
    false = evidence.false_evidence(real, absent, rng)
    fr = evidence.features(r, "ours", {}, prop, np.zeros((0, len(CLASSES))), override=real)[0]
    ff = evidence.features(r, "ours", {}, prop, np.zeros((0, len(CLASSES))), override=false)[0]
    con = [c for c in real if c["verdict"] == "contradicted"]
    n["images"] += 1; n["images_with_contradiction"] += bool(con); n["images_whose_tokens_change"] += key(fr) != key(ff)
    for a, b in zip(real, false):
        if a["verdict"] != "contradicted": continue
        n["contradicted_" + a["action"]] += 1
        for x, y in zip(a["regions"], b["regions"]):
            regv[x["verdict"]] += 1
            n["region_alt_tokens"] += bool(x["alt"]); n["region_alt_changed"] += x["alt"] != y["alt"]
        fa = evidence.features(dict(r, claims=[]), "ours", {}, prop, np.zeros((0, 1)), override=[a])[0]
        fb = evidence.features(dict(r, claims=[]), "ours", {}, prop, np.zeros((0, 1)), override=[b])[0]
        touched[a["action"]] += key(fa) != key(fb)
print(dict(n)); print("region verdicts inside contradicted records", dict(regv)); print("claims whose tokens change, by action", touched)
