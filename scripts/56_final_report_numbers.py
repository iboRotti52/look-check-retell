r"""Number macros and data figures for the final report (report/final/). CPU only; reads result files, runs no model.

    python scripts/56_final_report_numbers.py                      # main table: test if evaluated, else validation
    python scripts/56_final_report_numbers.py --split validation   # force the reported split
    python scripts/56_final_report_numbers.py --patch-drop         # use the patch-dropout pair (s4cd / cemd) as LCR-T, B0+

Inputs
    results/*.json                                       settled Look, Check, pilot and first-Retell results
    results/retell_eval_<split>_vs_<reference>.json      scripts/53_retell_eval.py score
    results/coco_chair_5000.json (optional)              scripts/55_coco_chair.py score --split test
    data/cache/pipeline/retell_eval_validation_*.json    captions for the qualitative rows (validation only)
Outputs: report/final/generated/{settled,retell,qualitative}.tex and report/final/figures/{look_check,retell_net}.pdf.
A missing input prints as "--" (\missing in main.tex); nothing is guessed. Test references are never read here.
"""
import argparse
import json

import numpy as np

from _common import C, COL_W, plt
from lcr import config

OUT = config.ROOT / "report" / "final"
R = config.RESULTS
DASH = r"\missing{}"      # printed as a visible "--"

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["validation", "test"])
ap.add_argument("--patch-drop", action="store_true")
ap.add_argument("--qual-system", default="LCR-A", help="system shown in the qualitative rows")
a = ap.parse_args()


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def num(x, digits=1, sign=False):
    if x is None or not np.isfinite(x):
        return DASH
    s = f"{x:{'+' if sign else ''}.{digits}f}"
    return f"${s}$" if sign else s


def with_ci(d, digits=1):
    """diff [lo, hi] from a `vs_<reference>` entry."""
    if d is None:
        return DASH
    lo, hi = d["ci95"]
    return f"${d['diff']:+.{digits}f}$ $[{lo:.{digits}f}, {hi:.{digits}f}]$"


def write(name, groups):
    """groups: [(source, {macro: value})]. Each group is preceded by a comment naming its source file."""
    lines = ["% written by scripts/56_final_report_numbers.py; do not edit by hand"]
    for source, values in groups:
        lines.append(f"% source: {source}")
        for k, v in values.items():
            assert k.isalpha(), k
            lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (OUT / "generated").mkdir(parents=True, exist_ok=True)
    (OUT / "generated" / f"{name}.tex").write_text("\n".join(lines) + "\n")


def savefig(fig, name):
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / f"{name}.pdf")
    plt.close(fig)


plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

# ---------------------------------------------------------------- settled results
bench = {k: load(R / f"look_benchmark_A_validation{s}.json")["all"] for k, s in
         dict(raw="", sink="_sink", v2="_look2", v4="_look4").items()}
e3, forced = load(R / "look_e3.json"), load(R / "look_forced_hallucination_B.json")
small, s4 = load(R / "look_small_object_B.json"), load(R / "check_s4_B.json")
boot = e3["bootstrap_final_vs_v3"]
mis, inv = forced["misidentified"], forced["invented_vs_appended_present"]
aurocs = [v["auroc"] for step in ("predict", "read") for v in inv[step].values()]
s3 = s4["rows"]["S3_positive_anchored_a0.075"]
pilot = load(config.ROOT / "report" / "progress1_pilot" / "pilot" / "pilot_partial.json")
st = pilot["strata"]
frac = lambda d: f"{d['k']}/{d['n']}"
ci = lambda d: f"[{100 * d['ci95'][0]:.0f}, {100 * d['ci95'][1]:.0f}]"
runs = {k: load(R / f"retell_{k}.json") for k in ("b0plus", "b2", "b3", "ours", "ours_sink")}
sink = runs["ours_sink"]
ciders = [r["conditions"]["real"]["CIDEr"] for r in runs.values()]
changed = [r["conditions"]["real"]["changed_captions"] for r in runs.values()]
verd = sink["evidence_stats"]["verdicts"]
att = [abs(v) for k, v in sink["gates"].items() if k.endswith("attn")]
ff = [abs(v) for k, v in sink["gates"].items() if k.endswith("ff")]

write("settled", [
    ("results/look_benchmark_A_validation{,_sink,_look2,_look4}.json", dict(
        FLRaw=num(bench["raw"]["region_att"]), FLSink=num(bench["sink"]["region_att"]), FLRank=num(bench["v2"]["region_att"]),
        FLFinal=num(bench["v4"]["region_att"]), FLDet=num(bench["raw"]["region_det"]), FLOracle=num(bench["raw"]["region_oracle"]),
        FLPointRaw=num(bench["raw"]["pointing"]), FLPointSink=num(bench["sink"]["pointing"]),
        FLPointChance=num(bench["raw"]["pointing_chance"]))),
    ("results/look_e3.json", dict(
        FLPerson=num(e3["final"]["person"]["region"]), FLThing=num(e3["final"]["thing"]["region"]),
        FLStuff=num(e3["final"]["stuff"]["region"]), FLGain=num(boot["all"]["delta_pp"]),
        FLGainCI="[{:.1f}, {:.1f}]".format(*boot["all"]["ci95_pp"]))),
    ("results/look_forced_hallucination_B.json", dict(
        FWn=mis["n"], FWLook=num(mis["predict"]["hit1"][0]), FWLookCI="[{:.1f}, {:.1f}]".format(*mis["predict"]["hit1"][1:]),
        FWDet=num(mis["b3_hit1"][0]), FWDetCI="[{:.1f}, {:.1f}]".format(*mis["b3_hit1"][1:]),
        FWRead=num(mis["read"]["hit1"][0]), FWInvN=inv["n_images"],
        FWAurocLo=num(min(aurocs), 2), FWAurocHi=num(max(aurocs), 2))),
    ("results/look_small_object_B.json (B_fit, non-person claims)", dict(
        FSImages=f"{small['images']:,}".replace(",", "{,}"), FSn=f"{small['counts']['without_filter']['n']:,}".replace(",", "{,}"), FSSmallN=small["counts"]["without_filter"]["small_n"],
        FSCover=num(small["rates"]["without_filter"]["top3"]), FSSmallBefore=num(small["rates"]["with_filter"]["small_top3"]),
        FSSmallAfter=num(small["rates"]["without_filter"]["small_top3"]))),
    ("results/check_s4_B.json, row S3_positive_anchored_a0.075", dict(
        FCThreeThing=num(100 * s3["FCR_thing"]), FCThreeCloth=num(100 * s3["FCR_clothing"]), FCThreeStuff=num(100 * s3["FCR_stuff"]),
        FCThreeClean=num(100 * s3["detection"]["clean_exclusive"]), FCThreeAll=num(100 * s3["detection"]["all"]),
        FCThreeSub=num(100 * s3["substitute_precision"]))),
    ("results/check_s4_B.json, rows S4a_no_rival@fcr03 and S4_S3_substitute@fcr03", dict(
        **{f"FC{p}{n}": num(100 * f(s4["rows"][row])) for p, row in
           (("NoRival", "S4a_no_rival@fcr03"), ("NoCentre", "S4_S3_substitute@fcr03")) for n, f in
           dict(Thing=lambda r: r["FCR_thing"], Cloth=lambda r: r["FCR_clothing"], Stuff=lambda r: r["FCR_stuff"],
                Clean=lambda r: r["detection"]["clean_exclusive"], All=lambda r: r["detection"]["all"],
                Sub=lambda r: r["substitute_precision"]).items()})),
    ("report/progress1_pilot/pilot/pilot_partial.json", dict(
        FPImages=pilot["cards_labelled"], FPNouns=pilot["nouns_labelled"],
        FPRandom=frac(st["random"]["claim_wrong"]), FPRandomPct=num(100 * st["random"]["claim_wrong"]["rate"]),
        FPRandomCI=ci(st["random"]["claim_wrong"]),
        FPReplace=frac(st["s4_replace"]["claim_wrong"]), FPReplaceCI=ci(st["s4_replace"]["claim_wrong"]),
        FPSub=frac(st["s4_replace"]["substitute_right_if_misidentified"]),
        FPSubCI=ci(st["s4_replace"]["substitute_right_if_misidentified"]),
        FPRemove=frac(st["s4_remove"]["claim_wrong"]), FPRemoveCI=ci(st["s4_remove"]["claim_wrong"]),
        FPHarm=frac(st["s4_remove"]["removal_harm"]), FPHarmCI=ci(st["s4_remove"]["removal_harm"]),
        FPStuff=frac(st["s4_remove"]["claim_wrong_by_kind"]["stuff"]),
        FPStuffCI=ci(st["s4_remove"]["claim_wrong_by_kind"]["stuff"]))),
    ("results/retell_{b0plus,b2,b3,ours,ours_sink}.json (first run, validation)", dict(
        FOCiderLo=num(min(ciders), 3), FOCiderHi=num(max(ciders), 3), FOChangedLo=num(min(changed)), FOChangedHi=num(max(changed)),
        FOMasked=num(sink["sensitivity"]["masked"]), FOFalse=num(sink["sensitivity"]["false"]),
        FOAdoptReal=num(sink["conditions"]["real"]["alternative_adopted"]),
        FOAdoptMasked=num(sink["conditions"]["masked"]["alternative_adopted"]),
        FOSupported=num(100 * verd["supported"] / sum(verd.values()), 0),
        FOUncertain=num(100 * verd["uncertain"] / sum(verd.values()), 0),
        FOContra=num(100 * verd["contradicted"] / sum(verd.values()), 0),
        FOGateAttn=num(float(np.mean(att)), 3), FOGateFF=num(float(np.mean(ff)), 3))),
])

GREY, INK = "#8A8A8A", C["black"]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(COL_W, 1.55), gridspec_kw=dict(width_ratios=[1, 1.12], wspace=.42))
steps = [("raw", bench["raw"]["region_att"]), ("+ sink", bench["sink"]["region_att"]), ("+ rank", bench["v2"]["region_att"]),
         ("+ smooth", e3["v3"]["all"]["region"]), ("+ heads", e3["final"]["all"]["region"])]
y = np.arange(len(steps))[::-1]
ax.barh(y, [v for _, v in steps], height=.62, color=[GREY] + [C["blue"]] * 4)
for yi, (_, v) in zip(y, steps):
    ax.text(v - 2 if v > 30 else v + 2, yi, f"{v:.1f}", va="center", ha="right" if v > 30 else "left", fontsize=6.5,
            color="white" if v > 30 else INK)
ax.axvline(bench["raw"]["region_det"], color=INK, lw=.8, ls="--")
ax.text(bench["raw"]["region_det"] - 2, 4.45, f"detector {bench['raw']['region_det']:.1f}", ha="right", va="bottom", fontsize=6)
ax.set(yticks=y, yticklabels=[n for n, _ in steps], xlim=(0, 100), ylim=(-.5, 5.0), xlabel="region accuracy (%)")
ax.set_title("(a) Look", loc="left", fontsize=7.5); ax.grid(axis="y", visible=False)
xy = lambda r: (100 * r["FCR_thing"], 100 * r["detection"]["clean_exclusive"])
curve = np.array([xy(r) for r in s4["S4_curve"].values()])
bx.plot(*curve.T, color=C["red"], lw=1.4, marker="o", ms=2.2)
star = xy(s4["S4_curve"][f"{s4['decision']['lam_star']:g}"])
bx.plot(*star, marker="*", ms=9, color=C["red"], mec="white", mew=.6)
bx.annotate(rf"S4, $\lambda$={s4['decision']['lam_star']:g}", star, (5.2, 71), fontsize=6.5, va="center",
            arrowprops=dict(arrowstyle="-", lw=.5, color=INK, shrinkB=4))
for row, name, m, dx, dy, ha in (("S2_five_way_z", "S2", "s", 0, 6, "center"), ("S3_positive_anchored_a0.075", "S3", "^", .7, -1, "left"),
                                 ("S4a_no_rival@fcr03", "S4, no rival", "D", .8, -4, "left")):
    p = xy(s4["rows"][row])
    bx.plot(*p, marker=m, ms=4.5, color=GREY, ls="none")
    bx.text(p[0] + dx, p[1] + dy, name, fontsize=6.5, ha=ha, va="center" if dx else "bottom")
bx.set(xlim=(0, 13), ylim=(15, 95), xlabel="false alarms, thing (%)", ylabel="clean swaps caught (%)")
bx.set_title("(b) Check", loc="left", fontsize=7.5)
savefig(fig, "look_check")

# ---------------------------------------------------------------- final Retell results
pair, cem = ("s4cd", "cemd") if a.patch_drop else ("s4c", "cem")
other, other_cem = ("s4c", "cem") if a.patch_drop else ("s4cd", "cemd")
BPLUS = f"b0plus_{pair}_lcr4"
SYSTEMS = {"Bz": ("B0", "B0"), "Bo": ("B1", "B1"), "Bp": (BPLUS, "B0+"), "T": (f"ours_{pair}_lcr4", "LCR-T"),
           "M": (f"ours_{cem}_lcr4", "LCR-T+CEM"), "G": ("LCR-G", "LCR-G"), "A": ("LCR-A", "LCR-A"), "Ap": ("LCR-Aplus", "LCR-A+")}
ABLATIONS = {"Td": f"ours_{other}_lcr4", "Md": f"ours_{other_cem}_lcr4", "Mk": "ours_cem_notrust_lcr4",
             "Mw": "ours_cem_withdraw_lcr4", "Gn": "LCR-G_norecheck"}
evals = {(s, ref): load(R / f"retell_eval_{s}_vs_{ref}.json") for s in ("B_cal", "validation", "test") for ref in ("B0", BPLUS)}
split = a.split or ("test" if evals["test", "B0"] else "validation")
coco = load(R / "coco_chair_5000.json")


def block(prefix, s, names):
    out = {}
    for key, name in names.items():
        r = get(evals[s, "B0"], "systems", name)
        p = prefix + key
        out |= {p + "Bleu": num(get(r, "BLEU-4")), p + "Cider": num(get(r, "CIDEr"), 3), p + "Ruor": num(get(r, "RUOR")),
                p + "Chg": num(get(r, "changed")), p + "Rep": num(get(r, "repaired")), p + "Lost": num(get(r, "lost")),
                p + "NetCI": with_ci(get(r, "vs_B0", "net")) if name != "B0" else DASH, p + "Net": num(get(r, "net"), 1, True),
                p + "CiderCI": with_ci(get(r, "vs_B0", "CIDEr"), 3), p + "Mask": num(get(r, "changed_when_masked")),
                p + "False": num(get(r, "changed_when_false")),
                p + "NetBp": with_ci(get(evals[s, BPLUS], "systems", name, "vs_" + BPLUS, "net")),
                p + "CiderBp": with_ci(get(evals[s, BPLUS], "systems", name, "vs_" + BPLUS, "CIDEr"), 3)}
    return out


main = {k: v[0] for k, v in SYSTEMS.items()}
groups = [(f"results/retell_eval_{split}_vs_B0.json and _vs_{BPLUS}.json",
           dict(RSplit=split, RImages=get(evals[split, "B0"], "images") or DASH) | block("R", split, main)),
          (f"results/retell_eval_B_cal_vs_B0.json and _vs_{BPLUS}.json",
           dict(DImages=get(evals["B_cal", "B0"], "images") or DASH) | block("D", "B_cal", main | ABLATIONS)),
          ("results/coco_chair_5000.json", dict(ChImages=get(coco, "images") or DASH) | {
              f"Ch{k}{m}": f(get(coco, "groups", "all", "systems", n)) for k, n in main.items() for m, f in dict(
                  I=lambda r: num(get(r, "CHAIR_i")), S=lambda r: num(get(r, "CHAIR_s")),
                  ICI=lambda r: with_ci(get(r, "vs_B0", "CHAIR_i"))).items()})]
write("retell", groups)

# net repair with paired 95% intervals; an empty row prints "--"
fig, ax = plt.subplots(figsize=(COL_W, 1.45))
rows = [(k, *SYSTEMS[k]) for k in SYSTEMS if k != "Bz"]
for i, (_, name, label) in enumerate(rows):
    y, seen = len(rows) - 1 - i, False
    for s, dy, col, m in (("validation", .17, C["blue"], "o"), ("test", -.17, C["red"], "s")):
        d = get(evals[s, "B0"], "systems", name, "vs_B0", "net")
        if d:
            seen = True
            ax.plot(d["ci95"], [y + dy] * 2, color=col, lw=1.4)
            ax.plot(d["diff"], y + dy, m, color=col, ms=4, mec="white", mew=.5)
    if not seen:
        ax.text(-.5, y, " -- ", ha="center", va="center", fontsize=8, bbox=dict(fc="white", ec="none", pad=.5))
for lab, col, m in (("validation", C["blue"], "o"), ("test", C["red"], "s")):
    ax.plot([], [], m + "-", color=col, ms=4, lw=1.4, label=lab)
if not (evals["validation", "B0"] or evals["test", "B0"]):
    ax.set_xlim(-1, 1); ax.set_xticks([0])
ax.axvline(0, color=INK, lw=.8)
ax.set(yticks=range(len(rows)), yticklabels=[r[2] for r in rows][::-1], ylim=(-.6, len(rows) - .4),
       xlabel="net repair (points of draft claims, 95% CI)")
ax.grid(axis="y", visible=False); ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, .5))
savefig(fig, "retell_net")


# ---------------------------------------------------------------- qualitative rows (validation only)
def qualitative(n=2):
    """First n images, in a seeded order, where the system changed the draft and by the reference proxy only
    repaired (no supported claim lost), and the first n where it only lost supported claims."""
    P = config.CACHE / "pipeline"
    d, rec = load(P / f"retell_eval_validation_{a.qual_system}.json"), P / "A_validation_lcr4.json"
    if d is None or not rec.exists():
        return {"Repaired": [], "Lost": []}, n
    from lcr import claims, data, guided
    rs = load(rec)
    found = {"Repaired": [], "Lost": []}
    for i in np.random.default_rng(config.SEED).permutation(len(rs)):
        r = rs[i]
        t = guided.trace(r, d["captions"][r["id"]], claims.reference_classes(data.references(r["id"])))
        kind = "Repaired" if t[2] and not t[4] else "Lost" if t[4] and not t[2] else None
        if kind and len(found[kind]) < n:
            found[kind].append((r["id"], r["draft"], d["captions"][r["id"]]))
    return found, n


esc = lambda s: s if s == DASH else "".join("\\" + c if c in "&%$#_{}" else c for c in s)
found, n = qualitative()
lines = ["% written by scripts/56_final_report_numbers.py; do not edit by hand",
         f"% source: data/cache/pipeline/retell_eval_validation_{a.qual_system}.json; first matches in a seeded order, not hand-picked"]
for kind, ex in found.items():
    for iid, draft, new in ex + [(DASH, DASH, DASH)] * (n - len(ex)):
        lines.append(f"{kind} & {esc(draft)} & {esc(new)} \\\\ % {iid if iid != DASH else 'no result yet'}")
(OUT / "generated" / "qualitative.tex").write_text("\n".join(lines) + "\n")

print("reported split:", split)
for (s, ref), d in evals.items():
    print(f"  {s:10s} vs {ref:18s}", "ok" if d else "missing -> --")
print("  COCO CHAIR", "ok" if coco else "missing -> --")
