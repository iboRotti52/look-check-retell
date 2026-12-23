"""Score a partial, single-annotator run of the B human pilot (docs/PILOT_PROTOKOL.md).

Standalone copy of the definitions in lcr.pilot.summarise_strata and lcr.metrics.wilson, so it runs without
torch. Only claims the annotator has labelled are counted (the rest of the sample is still blank).

    python score_partial_pilot.py key.json labels_pilot_b_Zeynep.csv [-o pilot_partial.json]
"""
import argparse
import csv
import json
import math
from statistics import NormalDist

STRATA = ("random", "s4_replace", "s4_remove", "s2_contradicted_s4_keep", "s4_keep_elsewhere", "s4_keep")


def wilson(k, n, alpha=0.05):
    if n == 0:
        return None
    z = NormalDist().inv_cdf(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0., mid - half), min(1., mid + half)]


def rate(k, n):
    return dict(k=k, n=n, rate=k / n if n else None, ci95=wilson(k, n))


ap = argparse.ArgumentParser()
ap.add_argument("key")
ap.add_argument("labels")
ap.add_argument("-o", "--out", default="pilot_partial.json")
a = ap.parse_args()

key = json.load(open(a.key))
rows = {(r["item"], int(r["noun_index"])): r for r in csv.DictReader(open(a.labels)) if r["label"]}
items = sorted({i for i, _ in rows})

out = dict(note="partial pilot: one annotator, no adjudication, no Cohen's kappa; only labelled claims count",
           annotator=sorted({r["annotator"] for r in rows.values()}), cards_labelled=len(items),
           first_card=items[0], last_card=items[-1], nouns_labelled=len(rows), strata={})
for g in STRATA:
    focus = [f for f in key["focus"] if f["stratum"] == g and (f["item"], f["noun_index"]) in rows]
    if not focus:
        continue
    lab = [(f, rows[(f["item"], f["noun_index"])]) for f in focus]
    dec = [(f, r) for f, r in lab if r["label"] in ("correct", "incorrect")]
    wrong = [(f, r) for f, r in dec if r["label"] == "incorrect"]
    res = dict(n_labelled=len(lab), n_uncertain=sum(r["label"] == "uncertain" for _, r in lab),
               n_not_object=sum(r["label"] == "na" for _, r in lab),
               claim_wrong=rate(len(wrong), len(dec)),
               error_types={t: sum((r["error_type"] or "uncertain") == t for _, r in wrong)
                            for t in ("misidentified", "invented", "uncertain")},
               claim_wrong_by_kind={kd: rate(sum(f["kind"] == kd for f, _ in wrong), sum(f["kind"] == kd for f, _ in dec))
                                    for kd in ("thing", "stuff") if any(f["kind"] == kd for f, _ in dec)},
               s4_action_on_wrong={})
    for f, _ in wrong:
        res["s4_action_on_wrong"][f["s4_action"]] = res["s4_action_on_wrong"].get(f["s4_action"], 0) + 1
    if g == "s4_remove":
        judged = [r for _, r in dec if r["error_type"] != "uncertain"]
        harm = [r["label"] == "correct" or r["error_type"] == "misidentified" for r in judged]
        res["removal_harm"] = rate(sum(harm), len(harm))
    if g == "s4_replace":
        sub = [r["substitute_ok"] for _, r in lab if r["substitute_ok"] in ("yes", "no")]
        res["substitute_right"] = rate(sub.count("yes"), len(sub))
        mis = [r["substitute_ok"] for _, r in wrong if r["error_type"] == "misidentified" and r["substitute_ok"] in ("yes", "no")]
        res["substitute_right_if_misidentified"] = rate(mis.count("yes"), len(mis))
    out["strata"][g] = res

json.dump(out, open(a.out, "w"), indent=1)
for g, r in out["strata"].items():
    c = r["claim_wrong"]
    print(f"{g:12s} wrong {c['k']}/{c['n']}", [round(100 * x, 1) for x in c["ci95"]] if c["ci95"] else "",
          r.get("substitute_right"), r.get("substitute_right_if_misidentified"), r.get("removal_harm"), r["claim_wrong_by_kind"])
