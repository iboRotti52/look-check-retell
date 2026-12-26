"""How much of LCR rests on the VQA witness, whose training images include COCO val2014? Dev and GIT with the VQA-free gates (fitted on cocofit beam claims). No model."""
import sys; sys.path[:0] = [".", "scripts", "explore/combined", "explore/redteam"]
import numpy as np
import final as Fi, final_gate as FG, human_gate as hg, dev as V
from lcr import cache, chair, coco, trust
from compare import cascade, worst
import d1_recompute as D
coco.register(); m = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); T = [t for t in FG.load() if t["src"] == 0]
F = {k: np.array([t[k] for t in T]) for k in ("margin", "share", "vqa", "lp", "right", "src")}; y = F["right"].astype(bool); auc = Fi.metrics.auroc
print("cocofit beam claims", len(y), "wrong", (~y).sum(), {k: round(auc(F[k][y], F[k][~y]), 3) for k in ("vqa", "margin", "share", "lp")})
for name, sp in (("BLIP dev", list(V.SPLITS)), ("GIT dev", [s + "-git" for s in V.SPLITS])):
    rows, C, tx = Fi.load(sp, m); print("stored zoomed files hold the cut:", "cut" in next(iter(tx.values())))
    if name == "BLIP dev": [tx.setdefault(k, {}).update(v) for s in sp for k, v in V.texts_for(s).items()]      # cut was stored in explore/zoom then
    dr = {r["id"]: r["draft"] for r in rows}; wrong = np.array([c["obj"] not in D.TR[c["id"]] for c in C]); print("==", name, len(C), "claims", wrong.sum(), "wrong")
    base = None
    for g, f in (("frozen gate", ["margin", "share", "vqa"]), ("margin+share", ["margin", "share"]), ("margin+share+lp", ["margin", "share", "lp"]), ("vqa only", ["vqa"])):
        w = FG.fit(np.c_[tuple(F[k] for k in f)].astype(float), y, F["src"], [0]); p = np.array([trust.p_supported(w, [c[k] for k in f]) for c in C])
        if g == "frozen gate": q = np.array([trust.p_supported(cache.load_json(Fi.HERE / "gate.json"), [c[k] for k in f]) for c in C]); print("refit equals gate.json to", np.abs(p - q).max())
        td = worst(C, p); new = dr | {i: cascade(dr[i], C[j]["cls"], tx[i, C[j]["cls"]], ("plus_look", "cut")) for i, j in td.items()}
        u = D.show(f"{g} ({len(td)} doubted, {sum(wrong[j] for j in td.values())} wrong)", D.stat(new, dr)); print(f"      AUROC {auc(p[~wrong], p[wrong]):.3f}")
        if base is None: base = u
        else: x = base - u; W = np.random.default_rng(5).multinomial(2000, np.ones(2000) / 2000, size=3000); print("      frozen minus this", x.mean().round(2), np.quantile(W @ x / 2000, [.025, .975]).round(2))
