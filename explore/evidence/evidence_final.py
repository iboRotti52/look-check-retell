"""Final comparison and frozen arbiters. Exploratory.

1. mentioned vs right with a third, independent truth: the blind visual audit in explore/ceilings (one judge, Claude, NOT human).
2. acting rules at the level of what Retell would touch.
3. coefficients fitted on B_fit are frozen in frozen_arbiters.json for the human-labelled COCO test (coco_mention_vs_right.py).

    OMP_NUM_THREADS=2 LCR_DEVICE=cpu .venv/bin/python explore/evidence/evidence_final.py
"""
from memory import *
from lcr import trust
from lcr.vocab import CLASS_INDEX
SETS = {"margin": ["margin"], "margin+X": ["margin", "X"], "captioner": ["cap_lp", "cap_vis_gain", "cap_entropy"],
        "LCR-A": ["margin", "cap_lp", "cap_vis_gain", "cap_entropy"], "LCR-A+X": ["margin", "X", "cap_lp", "cap_vis_gain", "cap_entropy"],
        "margin+X+VQA": ["margin", "X", "vqa_word"], "LCR-A+X+VQA": ["margin", "X", "cap_lp", "cap_vis_gain", "cap_entropy", "vqa_word"]}
fold = np.random.default_rng(415).integers(0, 5, ri.max() + 1)[ri]; O, Pcal, froz = {}, {}, {}
prob = lambda f, X: 1 / (1 + np.exp(-(f["w"][0] + (X - f["mu"]) / f["sd"] @ np.array(f["w"][1:]))))
for n, fs in SETS.items():
    X = np.c_[tuple(F[f] for f in fs)].astype(float); O[n] = np.zeros(len(k))
    for g in range(5): O[n][fold == g] = prob(trust.fit(X[fold != g], y[fold != g]), X[fold == g])
    f = trust.fit(X[~cal], y[~cal]); froz[n] = dict(f, features=fs); Pcal[n] = prob(f, X)
(OUT / "frozen_arbiters.json").write_text(json.dumps(dict(fitted_on="B_fit, automatic reference proxy", bundle_id=b["id"], arbiters=froz), indent=1))
u = ~y & ((v > .9) | (v < .5)); t = v > .9
print("1a. fitted to mentions; AUROC on mentions (B_cal) and on VQA truth among unmentioned claims (all B, out of fold), each with gain over LCR-A")
for n in SETS: print(f"  {n:13s} {fmt(boot(lambda w: [auc(Pcal[n][cal], y[cal], w), auc(Pcal[n][cal], y[cal], w) - auc(Pcal['LCR-A'][cal], y[cal], w)], ri[cal], 500))} | {fmt(boot(lambda w: [auc(O[n][u], t[u], w), auc(O[n][u], t[u], w) - auc(O['LCR-A'][u], t[u], w)], ri[u], 500))}")
aud = {(a["id"], CLASS_INDEX[a["cls"]]): a for a in json.loads((ROOT / "explore/ceilings/audit_labels.json").read_text())}
key = {(a["id"], CLASS_INDEX[a["cls"]]): a["N"] / a["m"] for a in json.loads((ROOT / "explore/ceilings/audit_key.json").read_text())}
ids = [r["id"] for r in load("A_B_lcr4.json")]; lab = np.array([aud.get((ids[r], c), {}).get("label", "-") for r, c in zip(ri, k)]); W = np.array([key.get((ids[r], c), 0.) for r, c in zip(ri, k)])
q = ~y & ((lab == "W") | (lab == "C")); a3 = (lab == "W") | (lab == "C")
print("1b. visual audit, unmentioned claims: wrong", (q & (lab == "W")).sum(), "correct", (q & (lab == "C")).sum(), "| mentioned: wrong", (y & (lab == "W")).sum(), "correct", (y & (lab == "C")).sum())
print("    RIGHT = correct vs wrong among unmentioned; MENTION = mentioned-correct vs unmentioned-correct; unweighted, then weighted to the pool")
mc = (lab == "C")
for n, s in {**{x: O[x] for x in SETS}, "cap_lp": F["cap_lp"], "cap_lp_null": F["cap_lp_null"], "cap_vis_gain": F["cap_vis_gain"], "cons": F["cons"], "X": F["X"], "vqa_word": v, "mem_best": F["mem_best"], "scene_det": F["scene_det"]}.items():
    print(f"  {n:13s} RIGHT {fmt(boot(lambda w: auc(s[q], mc[q], w), ri[q], 500))}  weighted {fmt(boot(lambda w: auc(s[q], mc[q], w * W[q]), ri[q], 500))} | MENTION {fmt(boot(lambda w: auc(s[mc], y[mc], w), ri[mc], 500))}")
rows = load("A_B_lcr4.json"); act = F["action"]; rep, rem, th = act == 2, act == 3, F["stuff"] == 0
s4sub = np.array([CLASS_INDEX.get(next(x for x in rows[r]["claims"] if x["cls"] == CLASSES[c])["rec_att"]["substitute"], 0) for r, c in zip(ri, k)])
pr = np.bincount(k[(~cal) & y], minlength=len(CLASSES)); common_name = pr[s4sub] > pr[k]; new = np.array([CNT[r][s] > 0 for r, s in zip(ri, s4sub)])
R_ = {"S4 as is": rep | rem, "S4 without stuff removals": rep | (rem & th), "LCR-A": (rep | rem) & (O["LCR-A"] < .5), "LCR-A without stuff": (rep | (rem & th)) & (O["LCR-A"] < .5),
      "replace: all; remove thing: VQA<.9": rep | (rem & th & (v < .9)), "VQA<.9 on everything but stuff": (rep | (rem & th)) & (v < .9),
      "replace: memory; remove thing: VQA<.9": (rep & (F["mem_look"] < 0)) | (rem & th & (v < .9)), "replace: commoner name; remove: VQA<.9": (rep & common_name) | (rem & th & (v < .9))}
harm = F["cnt"] > 0
print("2. acting rules: claims touched, share that people had named (certain harm), minus S4's share; audit wrong/correct among touched")
for lab_, part in (("all B", np.ones(len(k), bool)), ("B_cal", cal)):
    for n, r in R_.items():
        base = (rep | rem) & part; r = r & part
        print(f"  {lab_:6s}{n:42s}{r.sum():4d}  {fmt(boot(lambda w: [(w * (r & harm)).sum() / max((w * r).sum(), 1e-9), (w * (r & harm)).sum() / max((w * r).sum(), 1e-9) - (w * (base & harm)).sum() / (w * base).sum()], ri, 500))}  audit {(r & (lab == 'W')).sum()}/{(r & (lab == 'C')).sum()}")
