"""Per-claim features on half B from cached data -> explore/evidence/feats.npz (git-ignored) . CPU, about a minute.

    OMP_NUM_THREADS=2 LCR_DEVICE=cpu .venv/bin/python explore/evidence/evidence_extract.py
"""
import numpy as np
from common import *
from lcr import claims, look
from lcr import region_evidence as re_
from lcr.vocab import CLASSES, CLASS_INDEX, KIND

b = json.loads((ROOT / "results/lcr_check4_bundle.json").read_text())
tau = np.array([np.nan if t is None else t for t in b["tau"]], float)
M = re_.set_matrix(b["confusion"]); q = np.load(ROOT / "data/cache/owl" / b["query_file"]).astype(np.float32)
owl = mmap_npz(ROOT / "data/cache/owl/train.npz")
mp = np.load(P / "A_B_lcr4.maps.npz"); maps, owner = mp["maps"], {tuple(o): i for i, o in enumerate(mp["owner"])}
refs = references()
cap, vlm, cons = load("A_B_look4_capsig.json"), load("A_B_look4_vlm.json"), load("A_B_look4_cons.json")
rows = load("A_B_lcr4.json")
G = np.array([re_.GROUP[c] for c in CLASSES]); C = len(CLASSES)
X, XR, S, CNT, recs = [], [], [], [], []
for ri, r in enumerate(rows):
    i = int(r["id"].rsplit("_", 1)[1]); n = int(owl["count"][i])
    prop = {k: np.array(owl[k][i, :n]) for k in ("boxes", "objectness", "embeds", "shift", "scale")}
    lg = re_.proposal_logits(prop, q); rv = re_.rival_matrix(lg, M, b["rival_weight"])
    X.append(lg.max(0).astype(np.float32)); XR.append(rv.max(0).astype(np.float32))
    e = prop["embeds"].astype(np.float32); o = prop["objectness"].astype(np.float32)
    s = (e * o[:, None]).sum(0); S.append(s / (np.linalg.norm(s) + 1e-9))
    cnt = np.zeros(C, np.int8)
    for t in refs[r["id"]]:
        for c in claims.reference_classes([t]):
            if c in CLASS_INDEX: cnt[CLASS_INDEX[c]] += 1
    CNT.append(cnt)
    am = {c["cls"]: maps[owner[(ri, ci)]] for ci, c in enumerate(r["claims"])}
    vl = {c["cls"]: c for c in vlm.get(r["id"], {}).get("claims", [])}
    boxes = prop["boxes"].astype(np.float32)
    for ci, c in enumerate(r["claims"]):
        if c["kind"] == "person": continue
        k, rec, a = CLASS_INDEX[c["cls"]], c["rec_att"], am[c["cls"]]
        sg = cap[r["id"]].get(c["cls"])
        d = dict(ri=ri, k=k, stuff=c["kind"] == "stuff", part=re_.partition(r["id"]) == "cal", in_refs=bool(c["in_refs"]),
                 cnt=int(cnt[k]), action=["keep", "keep_elsewhere", "replace", "remove", "skip"].index(rec["action"]), tau=tau[k])
        d.update({f"cap_{x}": (sg or {}).get(x, np.nan) for x in ("lp", "entropy", "margin", "lp_null", "vis_gain", "rel_pos")})
        v = vl.get(c["cls"], {})
        d.update({x: v.get(x, np.nan) for x in ("vqa_yes", "vqa_ens", "vqa_word", "itm_full", "itm_drop", "itm_crop_att")})
        d["cons"], d["beam"] = (cons[r["id"]][z].get(c["cls"], 0.) for z in ("sample", "beam"))
        top = np.asarray(rec["region_indices"], int)
        d["X"], d["Xraw"] = float(rv[:, k].max()), float(lg[:, k].max())
        d["R"] = float(rv[top, k].max()) if len(top) else np.nan
        d["R1"] = float(lg[top[0], k]) if len(top) else np.nan
        j = int(np.argmax(lg[:, k])); bj = boxes[j:j + 1]
        area = float(look.box_area(bj)[0]); mass = float(look.attention_mass(a, bj)[0])
        d.update(det_area=area, agree_mass=mass, agree_excess=mass - area, agree_dens=float(np.log((mass + 1e-3) / (area + 1e-3))))
        if len(top): d["agree_iou"] = float(look.iou(boxes[top[0]], bj).max()) if hasattr(look, "iou") else np.nan
        else: d["agree_iou"] = np.nan
        # attention averaged under the detector's softmax over boxes: soft agreement, no hard box choice
        w = np.exp(lg[:, k] - lg[:, k].max()); ex = look.excess_mass(a, boxes); d["agree_soft"] = float((w * ex).sum() / w.sum())
        p = a.ravel() / a.sum(); d["map_ent"] = float(-(p * np.log(p + 1e-12)).sum()); d["look_excess"] = rec["excess"]
        oth = [m for z, m in am.items() if z != c["cls"]]
        d["map_share"] = max([float(np.minimum(p, m.ravel() / m.sum()).sum()) for m in oth], default=0.)
        gm = (G == G[k]); d["grp_best"] = float(lg[:, gm].max()); d["grp_region"] = float(lg[top][:, gm].max()) if len(top) else np.nan
        # the claim's rank among all classes at Look's first box, and how loudly the best rival speaks there
        d["rank1"] = float((lg[top[0]] > lg[top[0], k]).sum()) if len(top) else np.nan
        recs.append(d)
F = {k: np.array([d[k] for d in recs], np.float32) for k in recs[0]}
np.savez(OUT / "feats.npz", imgX=np.array(X), imgXR=np.array(XR), scene=np.array(S, np.float32), refcnt=np.array(CNT),
         tau_all=tau, img_cal=np.array([re_.partition(r["id"]) == "cal" for r in rows]), **F)
print(len(recs), "claims;", {k: int(np.isnan(v).sum()) for k, v in F.items() if np.isnan(v).any()})
