"""The system read on dev (apply) against the system to be frozen (cascade + filter): every difference, and what the filter calls broken."""
import sys; sys.path[:0] = [".", "scripts", "explore/combined", "explore/redteam"]
import json, numpy as np, dev as V, d1_recompute as D
from compare import apply, cascade, broken
from lcr import claims
E = json.load(open("explore/combined/dev_edits.json")); tx = {}; [tx.update(V.texts_for(s)) for s in V.SPLITS]
dr = {r["id"]: r["draft"] for s in V.SPLITS for r in json.load(open(D.P + f"A_{s}_lcr4.json"))}; new = dict(dr)
for e in E:
    t = tx[e["id"], e["cls"]]; new[e["id"]] = cascade(e["draft"], e["cls"], t, ("plus_look", "cut"))
    if new[e["id"]] != e["new"]: print(e["wrong"], e["cls"], "|", e["draft"], "| APPLY", e["new"], "| FINAL", new[e["id"]], "| lens", len(claims.words(t["plus_look"])), len(claims.words(e["draft"])))
D.show("dev: frozen system", D.stat(new, dr)); D.show("dev: as reported", D.stat(D.load("coco_eval_cocodev{}_LCR.json"), dr))
G = json.load(open(D.P + "lcr_external_git_captions.json"))
allb = 0
for s in ("cocofit0", "cocofit1", "cocofit2", "cocodev0", "cocodev1"):
    z = json.load(open(f"explore/combined/out/zoomed_{s}.json")); n = b = 0; dd = {r["id"]: r["draft"] for r in json.load(open(D.P + f"A_{s}_lcr4.json"))}
    c = 0
    for i, q in z.items():
        for v in q.values():
            n += 1; b += broken(v["plus_look"], dd[i]); c += broken(v["plus_ctrl"], dd[i])
    print(s, "claims", n, "plus_look filtered", b, "plus_ctrl filtered", c)
