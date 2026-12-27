"""Every number of the final report -> report/final/generated/numbers.tex, judge.tex rows and macros. No number is typed by hand.

    .venv/bin/python scripts/62_report_numbers.py            # the test results; what does not exist yet becomes a red "??"
    .venv/bin/python scripts/62_report_numbers.py --dev      # development numbers in the same places, with a red warning on the title page (layout only)"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; A = ROOT / "explore/dalga2/ana"
ap = argparse.ArgumentParser(); ap.add_argument("--dev", action="store_true"); dev = ap.parse_args().dev
load = lambda f: json.loads(f.read_text()) if f.exists() else {}
R, X2, X3 = ROOT / "results", ROOT / "output/reh_exam2/results", ROOT / "output/reh_exam3/results"
if dev:
    W, WJ, C, F, FG, OJ, s = load(R / "lcr_exam_witness_rehearsal.json"), {}, load(X2 / "lcr_exam_rehearsal.json"), load(X3 / "lcr_exam_flickr_validation.json"), load(X3 / "lcr_exam_flickr_validation-git.json"), load(R / "lcr_exam_judge_rehearsal.json"), "validation"
else:
    W, WJ, C, F, FG, OJ, s = load(R / "lcr_exam_witness.json"), load(R / "lcr_exam_witness_judge.json"), load(R / "lcr_exam_coco.json"), load(R / "lcr_exam_flickr_test.json"), load(R / "lcr_exam_flickr_test-git.json"), load(R / "lcr_exam_judge.json"), "test"
M, NONE = {}, r"\missing"


def get(d, *k):
    for q in k:
        try:
            d = d[q]
        except (KeyError, IndexError, TypeError):
            return None
    return d


num = lambda x, n=2, plus=False: NONE if x is None else f"${'+' if plus and x > 0 else ''}{x:.{n}f}$".replace("$-", "$-")
ci = lambda v, n=2: NONE if v is None else f"[{v[0]:.{n}f}, {v[1]:.{n}f}]".replace("-", r"$-$")
pair = lambda v: NONE if v is None else f"{v[0]}/{v[1]}"

# rows of the main table
n_coco = 2000 if dev else 5000; n_fl = 1000
M["NCoco"], M["NFlickr"] = f"{n_coco:,}".replace(",", "{,}"), "1{,}000"
for m, a in dict(Bz="B0", Lc="LCR", Tt="T", Tp="T@plain", Tn="T@no_look", Te="T@elsewhere", Tr="T@rewrite", Di="direct").items():
    r = get(W, "coco", a); M[f"{m}U"], M[f"{m}UCI"] = num(get(r, "U", 0)), ci(r and r["U"][1:]); M[f"{m}Ch"] = num(get(r, "CHAIR_i", 0)); M[f"{m}Ci"] = num(get(r, "CIDEr"), 3); M[f"{m}Changed"] = NONE if not r else f"{100 * r['changed'] / n_coco:.0f}"; M[f"{m}Rem"], M[f"{m}Add"] = pair(get(r, "removed")), pair(get(r, "added")); M[f"{m}Fl"], M[f"{m}Gi"] = num(get(W, s, a, "CIDEr"), 3), num(get(W, f"{s}-git", a, "CIDEr"), 3)
for m, a in dict(Bp="B0+", Re="retell", Wo="LCR@words").items():
    r = get(C, "systems", a); M[f"{m}U"], M[f"{m}UCI"] = num(get(r, "U", 0)), ci(r and r["U"][1:]); M[f"{m}Ch"], M[f"{m}Ci"] = num(get(r, "CHAIR_i", 0)), num(get(r, "CIDEr"), 3); M[f"{m}Changed"] = NONE if not r else f"{100 * r['changed'] / n_coco:.0f}"; M[f"{m}Rem"], M[f"{m}Add"] = pair(get(r, "removed")), pair(get(r, "added")); M[f"{m}Fl"], M[f"{m}Gi"] = num(get(F, "systems", a, "CIDEr"), 3), num(get(FG, "systems", a, "CIDEr"), 3)
# version two (explore/v2/exam_v2.py)
V, VJ = load(R / f"v2_exam{'_rehearsal' if dev else ''}.json"), {} if dev else load(R / "v2_exam_judge.json"); r = get(V, "coco", "V2"); M["VvSystem"] = get(V, "system") or NONE
M["VvU"], M["VvUCI"] = num(get(r, "U", 0)), ci(r and r["U"][1:]); M["VvCh"], M["VvCi"] = num(get(r, "CHAIR_i", 0)), num(get(r, "CIDEr"), 3); M["VvChanged"] = NONE if not r else f"{100 * r['changed'] / n_coco:.0f}"; M["VvRem"], M["VvAdd"] = pair(get(r, "removed")), pair(get(r, "added")); M["VvFl"], M["VvGi"] = num(get(V, s, "V2"), 3), num(get(V, f"{s}-git", "V2"), 3)
for m, k in dict(VT="U: V2 - T", VL="U: V2 - LCR").items():
    d = get(V, k); M[m], M[f"{m}CI"] = num(get(d, 0), 2, True), ci(d and d[1:])
for m, t in dict(VO="final_v2_test_ours", VG="final_v2_test_git", VC="final_v2_test_coco", VF="Flickr8k together").items():
    for q, k in dict(B="V2 vs B0", T="V2 vs T", L="V2 vs LCR").items():
        r = get(VJ, "rounds", t, k); M[f"{m}{q}"] = NONE if not r else f"{r['better']}/{r['worse']}/{r['tie']}"
v = get(VJ, "rounds", "all_v2_test_faults", "faulty_percent", "V2"); M["FaultV"], M["FaultVCI"] = NONE if v is None else f"{v[0]:.0f}", NONE if not v else f"[{v[1]:.0f}, {v[2]:.0f}]"
# the main system, word by word (explore/v3/exam_v3.py)
Y, YJ = load(R / f"v3_exam{'_rehearsal' if dev else ''}.json"), {} if dev else load(R / "v3_exam_judge.json"); r = get(Y, "coco", "V3")
M["WbU"], M["WbUCI"] = num(get(r, "U", 0)), ci(r and r["U"][1:]); M["WbCh"], M["WbCi"] = num(get(r, "CHAIR_i", 0)), num(get(r, "CIDEr"), 3); M["WbChanged"] = NONE if not r else f"{100 * r['changed'] / n_coco:.0f}"; M["WbRem"], M["WbAdd"] = pair(get(r, "removed")), pair(get(r, "added")); M["WbFl"], M["WbGi"] = num(get(Y, s, "V3"), 3), num(get(Y, f"{s}-git", "V3"), 3)
r = get(Y, "coco", "OBJ"); M["ObU"], M["ObUCI"] = num(get(r, "U", 0)), ci(r and r["U"][1:]); M["ObCh"], M["ObCi"] = num(get(r, "CHAIR_i", 0)), num(get(r, "CIDEr"), 3); M["ObChanged"] = NONE if not r else f"{100 * r['changed'] / n_coco:.0f}"; M["ObRem"], M["ObAdd"] = pair(get(r, "removed")), pair(get(r, "added")); M["ObFl"], M["ObGi"] = num(get(Y, s, "OBJ"), 3), num(get(Y, f"{s}-git", "OBJ"), 3)
for m, k in dict(WbOb="U: V3 - OBJ", WbVv="U: V3 - V2", WbTt="U: V3 - T", WbLc="U: V3 - LCR").items():
    d = get(Y, k); M[m], M[f"{m}CI"] = num(get(d, 0), 2, True), ci(d and d[1:])
k = get(Y, "look"); M["LkN"], M["LkWrong"] = NONE if not k else f"{k['words']:,}".replace(",", "{,}"), NONE if not k else str(k["wrong"])
for m, q in dict(LkBoth="both", LkOther="other", LkPhoto="photo").items():
    M[m] = num(get(k, "arms", q, "auroc"), 3)
for m, q in dict(LkDO="both - other", LkDP="both - photo").items():
    d = get(k, q); M[m], M[f"{m}CI"] = num(get(d, 0), 3, True), ci(d and d[1:], 3)
for m, t in dict(QO="final_v3_test_ours", QG="final_v3_test_git", QC="final_v3_test_coco", QF="Flickr8k together").items():
    for q, k in dict(B="V3 vs B0", O="V3 vs OBJ", V="V3 vs V2", L="V3 vs LCR").items():
        r = get(YJ, "rounds", t, k); M[f"{m}{q}"] = NONE if not r else f"{r['better']}/{r['worse']}/{r['tie']}"
for m, a in dict(W="V3", V="V2").items():
    v = get(YJ, "rounds", "all_v3_test_faults", "faulty_percent", a)
    if v or m == "W":
        M[f"Fault{m}"], M[f"Fault{m}CI"] = NONE if v is None else f"{v[0]:.0f}", NONE if not v else f"[{v[1]:.0f}, {v[2]:.0f}]"
# what the net repair rate is made of, and the kinds of faults the reader marked
for m, a in dict(Wb="V3", Ob="OBJ").items():
    r = get(Y, "coco", a); M[f"{m}Wrong"], M[f"{m}Right"] = (NONE, NONE) if not r else (str(r["removed"][0] - r["added"][0]), num(r["added"][1] - r["removed"][1], 0, True))
q, l = load(ROOT / "output/judge/all_v3_test_faults/key.json").get("items"), load(ROOT / "output/judge/all_v3_test_faults/labels.json")
for m, a in dict(B="B0", W="V3").items():
    for k in ("object", "action", "count", "attribute"):
        M[f"Kind{m}{k.capitalize()}"] = NONE if dev or not (q and l) else str(sum(l[str(n + 1)][x["letters"][a]][k] > 0 for n, x in enumerate(q)))
# primaries and Look
for m, k in dict(PTwo="U: T - T@plain", LookNo="U: T - T@no_look", LookElse="U: T - T@elsewhere").items():
    M[m], M[f"{m}CI"], M[f"{m}CIw"] = num(get(W, k, "value"), 2, True), ci(get(W, k, "ci95")), ci(get(W, k, "ci975"))
d = get(C, "systems", "LCR@words", "LCR_U_minus_this"); M["POne"], M["POneCI"] = num(get(d, 0), 2, True), ci(d and d[1:])
p = get(W, "place"); M["PlaceN"], M["PlaceLook"], M["PlaceElse"] = (NONE if not p else str(p[k]) for k in ("pictures", "only_look", "only_elsewhere")); v = get(p, "p_two_sided"); M["PlaceP"] = NONE if v is None else "<0.001" if v < .001 else f"={v:.3f}"
# blind judge of the test
J = get(WJ, "rounds") or {}
for m, t in dict(JO="final_chain_test_ours", JG="final_chain_test_git", JC="final_chain_test_coco", JF="Flickr8k together").items():
    for q, k in dict(B="T vs B0", L="T vs LCR", W="T vs rewrite", O="LCR vs B0").items():
        r = get(J, t, k); M[f"{m}{q}"] = NONE if not r else f"{r['better']}/{r['worse']}/{r['tie']}"; M[f"{m}{q}Abs"] = NONE if not r else f"{r['absent'][0]}$\\to${r['absent'][1]}"
f = get(J, "all_chain_test_faults"); fp = lambda v: NONE if v is None else f"{v[0]:.0f}"
for m, a in dict(B="B0", L="LCR", T="T", W="rewrite").items():
    v = get(f, "faulty_percent", a); M[f"Fault{m}"], M[f"Fault{m}CI"] = fp(v), NONE if not v else f"[{v[1]:.0f}, {v[2]:.0f}]"
g = get(YJ, "rounds", "all_v3_test_faults", "faulty_percent")
if g:                                                  # one table, one round: every column from the main system's judge
    for m, a in dict(B="B0", L="LCR", V="V2", O="OBJ", W="V3").items():
        v = g.get(a); M[f"Fault{m}"], M[f"Fault{m}CI"] = fp(v), NONE if not v else f"[{v[1]:.0f}, {v[2]:.0f}]"
    v = get(YJ, "rounds", "all_v3_test_faults", "V3_minus_B0"); M["FaultWB"], M["FaultWBCI"] = f"${v[0]:.0f}$", ci(v[1:], 0)
v = get(f, "T_minus_B0"); M["FaultTB"], M["FaultTBCI"] = NONE if not v else f"${v[0]:.0f}$", ci(v and v[1:], 0)
# development results that do not change any more
P, Q, O, G = load(A / "witness_people.json"), load(A / "witness.json"), load(A / "witness_objects.json"), load(A / "judged_chain.json"); H = load(ROOT / "explore/dalga2/literatur/human.json"); E = load(A / "flagged.json"); a3 = lambda x: f"{x:.2f}".lstrip("0")
u, w = Q["flickr/untouched"], Q["flickr/all"]; M |= dict(DevUnN=str(u["n"]), DevUnFaulty=str(u["faulty"]), DevUnAuc=a3(u["auroc"]), DevAllAuc=a3(w["auroc"]), PeopleAuc=a3(P["cocodev/all"]["auroc"]), PeopleCI=f"[{a3(P['cocodev/all']['ci95'][0])}, {a3(P['cocodev/all']['ci95'][1])}]", PeopleN=f"{P['cocodev/all']['n']:,}".replace(",", "{,}"), PeopleObjAuc=a3(P["cocodev/object"]["auroc"]), PeopleEye=a3(H["cocodev"]["eye"]["auroc"]), PeopleTruth=a3(H["cocodev"]["definition"]["auroc"]), PeopleItm=a3(H["cocodev"]["itm_all"]["auroc"]), ObjCaught=str(O["drafts"]["caught"]), ObjWrong=str(O["drafts"]["wrong_object"]), Unnoticed=f"{100 * E['nothing_doubted_share']:.0f}")
r = G["both: T - LCR"]; M |= dict(DevJ=f"{r['better']}/{r['worse']}/{r['tie']}", DevJn=str(r["n"]), DevJAbs=f"{r['absent'][0]} to {r['absent'][1]}")
q, q1 = load(ROOT / "explore/v2/judged_v2b.json")["both: union - T"], load(ROOT / "explore/v2/judged_v2.json")["ours: infill - T"]; M |= dict(DevVJ=f"{q['better']}/{q['worse']}/{q['tie']}", DevVJn=str(q["n"]), DevIJ=f"{q1['better']}/{q1['worse']}/{q1['tie']}")
plain = lambda v: v.replace("$", "").replace("{,}", ",").replace(r"\to", " → ").replace(r"\missing", "??").replace("-", "−") if isinstance(v, str) else v; (ROOT / "output/slides").mkdir(parents=True, exist_ok=True); (ROOT / "output/slides/numbers.json").write_text(json.dumps(dict(dev=dev, **{k: plain(v) for k, v in M.items()}), indent=0, ensure_ascii=False))
o = ROOT / "report/final/generated/numbers.tex"; o.write_text("% written by scripts/62_report_numbers.py; do not edit\n" + (r"\newcommand{\devnote}{\\ \textcolor{red}{\large DEVELOPMENT NUMBERS -- LAYOUT ONLY}}" if dev else r"\newcommand{\devnote}{}") + "\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items())); print(o, len(M), "macros,", sum(v == NONE for v in M.values()), "missing")
