"""Texts of the blind exam kalan_hata_1 (BEKLENTI.md). CPU. Then:
    .venv/bin/python explore/learned/judge_distinct.py make kalan_hata_1 explore/genel/kalan_hata/tmp/exam_texts.json draft new
    bash explore/learned/astra_judge.sh kalan_hata_1
    LCR_DEVICE=cpu .venv/bin/python explore/genel/kalan_hata/read_exam.py"""
from common import *
import lcr_rows
from once import once

CAP = ("", "-git", "-n1", "-n2", "-blip2", "-blipl", "-vitgpt2"); J = cache.load_json; T = {}
for s in ("cocofit0", "cocofit1", "cocofit2", "cocodev0", "cocodev1"):
    for c in CAP:
        if place("explore/combined/out", f"verb_{s}{c}.json") and place("explore/combined/out", f"sys_{s}{c}.json"):
            for i, t in lcr_rows.rows(s + c)["system"].items():
                if once(t) != t:
                    T[f"once{c}|{i}"] = dict(draft=t, new=once(t))
seen = {k["id"] for t in ("final_beam", "final_git") for k in J(ROOT / f"output/judge/{t}/key.json")["items"] if k["B0"] != k["LCR"]} | {k["id"] for k in J(ROOT / "output/judge/all_random/key.json")["items"]}
old = {(k["draft"], k["id"]) for k in J(ROOT / "output/judge/verb_fit/key.json")["items"]}; A, O = {}, {}
for s in ("cocofit0", "cocodev0", "cocodev1"):
    for c in ("-n1", "-n2", "-blip2", "-blipl", "-vitgpt2"):
        if (p := place("explore/combined/out", f"verb_{s}{c}.json")):
            for i, v in J(p).items():
                if v["tell"] and v["tell"] != v["draft"] and i not in seen and (v["draft"], i) not in old:
                    (A if v["lemma"] in ("play", "look") else O)[f"{'A' if v['lemma'] in ('play', 'look') else 'O'}{c}|{i}"] = dict(draft=v["draft"], new=v["tell"])
k = sorted(O); k = [k[j] for j in np.random.default_rng(415).permutation(len(k))[:45]]; T |= A | {j: O[j] for j in k}
print("once", sum(x.startswith("once") for x in T), "play/look", len(A), "others", len(k), "of", len(O), "all", len(T)); cache.save_json(T, HERE / "tmp/exam_texts.json")
