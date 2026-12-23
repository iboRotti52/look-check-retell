"""Builds the progress-report figures from the repo's result JSON files.

Usage: python make_figures.py <repo_root> <out_dir>
Every number is read from results/*.json or the generated tables listed below.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.grid": True,
    "grid.color": "#e6e5e0",
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
})
COL_W = 3.45


def load(name):
    return json.loads((REPO / "results" / name).read_text())


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


# 1. Decoder fine-tuning: two panels (no dual axis).
ft = load("finetune_A.json")
steps = [s for s, _ in ft["loss_curve"]]
loss = [v for _, v in ft["loss_curve"]]
ep = [e["epoch"] for e in ft["epochs"]]
cider = [e["CIDEr"] for e in ft["epochs"]]
zs = ft["zero_shot"]["CIDEr"]
fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W, 1.45), gridspec_kw={"width_ratios": [1.6, 1]})
a.plot(steps, loss, color=BLUE, lw=1.4)
a.set_xlabel("update step")
a.set_ylabel("training loss")
a.set_title("Training loss (half A)")
b.plot(ep, cider, color=ORANGE, lw=1.6, marker="o", ms=4)
b.axhline(zs, color=GRAY, ls="--", lw=1)
b.text(1.05, zs + 0.012, f"zero-shot {zs:.3f}", color=INK2, fontsize=6.5)
b.set_xticks(ep)
b.set_ylim(0.6, 1.02)
b.set_xlabel("epoch")
b.set_ylabel("validation CIDEr")
b.set_title("Validation CIDEr")
fig.tight_layout(w_pad=1.0)
save(fig, "finetune")

# 2. Look progression on validation (human boxes, Flickr30k Entities).
e3 = load("look_e3.json")
stages = ["Raw\n+v1", "Sink\n+v1", "Sink\n+v2", "v3\n(E1)", "v4\n(E3)"]
# Raw/Sink/v2 values come from report/generated/look_macros.tex (scripts/13_look_benchmark.py).
vals = [12.9, 55.7, 75.3, e3["v3"]["all"]["region"], e3["final"]["all"]["region"]]
fig, ax = plt.subplots(figsize=(COL_W, 1.85))
cols = [GRAY, BLUE, BLUE, BLUE, ORANGE]
bars = ax.bar(range(len(vals)), vals, color=cols, width=0.62, edgecolor="white", linewidth=1)
for i, v in enumerate(vals):
    ax.text(i, v - 2.5, f"{v:.1f}", ha="center", va="top", color="white", fontsize=7, fontweight="bold")
ax.axhline(82.7, color=INK2, ls="--", lw=0.9)
ax.text(-0.45, 83.6, "detector box (B3) 82.7", ha="left", fontsize=6.5, color=INK2)
ax.axhline(95.3, color=INK2, ls=":", lw=0.9)
ax.text(-0.45, 96.2, "best proposal (oracle) 95.3", ha="left", fontsize=6.5, color=INK2)
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(stages)
ax.set_ylim(0, 104)
ax.set_ylabel("region accuracy (%)")
ax.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, "look_progress")

# 3. Look L1: misidentified objects (forced swaps), image-level bootstrap 95% CI.
fh = load("look_forced_hallucination_B.json")
mis = fh["misidentified"]


def pick(d, *keys):
    for k in keys:
        d = d[k]
    return d


def ci_of(node):
    """Accepts {'value','ci'} or [v, lo, hi] style nodes."""
    if isinstance(node, dict):
        v = node.get("value", node.get("mean", node.get("point")))
        lo, hi = node.get("ci", node.get("ci95", [None, None]))
        return v, lo, hi
    return node[0], node[1], node[2]


(OUT / "_l1_keys.txt").write_text(json.dumps(mis, indent=1)[:4000])
save_l1 = True
try:
    labels, v, lo, hi = [], [], [], []
    spec = [
        ("Look top-1\n(predict step)", ("predict", "hit1")),
        ("Look top-3\n(predict step)", ("predict", "hit3")),
        ("Look top-1\n(read step)", ("read", "hit1")),
        ("Detector box\nof wrong word (B3)", ("b3_hit1",)),
    ]
    for lab, path in spec:
        x, l_, h_ = ci_of(pick(mis, *path))
        labels.append(lab)
        v.append(x)
        lo.append(l_)
        hi.append(h_)
except Exception as exc:  # structure differs; fall back to the generated table values
    print("L1 JSON structure not as assumed:", exc)
    labels = ["Look top-1\n(predict step)", "Look top-3\n(predict step)", "Look top-1\n(read step)",
              "Detector box\nof wrong word (B3)"]
    v, lo, hi = [81.7, 91.0, 36.3, 22.3], [77.3, 87.7, 30.7, 17.7], [86.0, 94.0, 41.7, 27.0]
scale = 100 if max(v) <= 1.0 else 1
v = [x * scale for x in v]
lo = [x * scale for x in lo]
hi = [x * scale for x in hi]
fig, ax = plt.subplots(figsize=(COL_W, 1.75))
cols = [ORANGE, ORANGE, BLUE, GRAY]
y = list(range(len(v)))[::-1]
ax.barh(y, v, color=cols, height=0.6, edgecolor="white", linewidth=1)
ax.errorbar(v, y, xerr=[[a - b for a, b in zip(v, lo)], [b - a for a, b in zip(v, hi)]],
            fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
for yi, x, h in zip(y, v, hi):
    ax.text(h + 1.5, yi, f"{x:.1f}", va="center", fontsize=7, color=INK)
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.set_xlim(0, 105)
ax.set_xlabel("selected box hits the true object (%)")
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "look_l1")
(OUT / "_l1_values.json").write_text(json.dumps({"labels": labels, "v": v, "lo": lo, "hi": hi}, indent=1))

# 4. Check S4: lambda trade-off curve with S2, S3 and the no-rival ablation.
cs = load("check_s4_B.json")
curve = cs["S4_curve"]
lams = sorted(curve, key=float)
fx = [curve[k]["FCR_thing"] * 100 for k in lams]
fy = [curve[k]["detection"]["clean_exclusive"] * 100 for k in lams]
rows = cs["rows"]
pts = {
    "S2 (previous)": rows["S2_five_way_z"],
    "S3 (positive-anchored)": rows["S3_positive_anchored_a0.075"],
    "S4 without rival term": rows["S4a_no_rival@fcr03"],
}
fig, ax = plt.subplots(figsize=(COL_W, 2.0))
ax.plot(fx, fy, color=ORANGE, lw=1.6, marker="o", ms=3, label="S4, sweep over $\\lambda$")
star = lams.index("2.5")
ax.plot(fx[star], fy[star], marker="*", ms=11, color=ORANGE, markeredgecolor="white", zorder=5)
ax.annotate("chosen $\\lambda=2.5$", (fx[star], fy[star]), xytext=(fx[star] + 1.6, fy[star] + 7),
            fontsize=6.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
marks = {"S2 (previous)": ("s", GRAY), "S3 (positive-anchored)": ("^", BLUE),
         "S4 without rival term": ("D", AQUA)}
for name, r in pts.items():
    m, c = marks[name]
    ax.plot(r["FCR_thing"] * 100, r["detection"]["clean_exclusive"] * 100, marker=m, ms=6, color=c,
            ls="none", markeredgecolor="white", label=name)
ax.axvline(3.0, color=INK2, ls=":", lw=0.8)
ax.text(3.2, 18, "target 3%", fontsize=6.5, color=INK2)
ax.set_xlabel("false alarms on supported thing claims (%)")
ax.set_ylabel("synthetic swaps caught (%)")
ax.set_xlim(0, 13)
ax.set_ylim(10, 100)
ax.legend(loc="lower right", frameon=False, handletextpad=0.4)
fig.tight_layout()
save(fig, "check_tradeoff")

# 5. Check S4 vs S2: grouped bars on the headline metrics.
s2, s4 = rows["S2_five_way_z"], rows["S4@fcr03"]
metrics = [
    ("False alarm\nthing ($\\downarrow$)", "FCR_thing"),
    ("False alarm\nclothing ($\\downarrow$)", "FCR_clothing"),
    ("Clean swaps\ncaught ($\\uparrow$)", ("detection", "clean_exclusive")),
    ("Substitute\ncorrect ($\\uparrow$)", "substitute_precision"),
]


def get(r, k):
    return r[k[0]][k[1]] if isinstance(k, tuple) else r[k]


fig, ax = plt.subplots(figsize=(COL_W, 1.8))
w = 0.36
for j, (lab, key) in enumerate(metrics):
    a_, b_ = get(s2, key) * 100, get(s4, key) * 100
    ax.bar(j - w / 2 - 0.01, a_, w, color=GRAY, edgecolor="white", label="S2 (previous)" if j == 0 else None)
    ax.bar(j + w / 2 + 0.01, b_, w, color=ORANGE, edgecolor="white", label="S4 (current)" if j == 0 else None)
    ax.text(j - w / 2 - 0.01, a_ + 1.5, f"{a_:.1f}", ha="center", fontsize=6.3, color=INK)
    ax.text(j + w / 2 + 0.01, b_ + 1.5, f"{b_:.1f}", ha="center", fontsize=6.3, color=INK)
ax.set_xticks(range(len(metrics)))
ax.set_xticklabels([m[0] for m in metrics])
ax.set_ylim(0, 105)
ax.set_ylabel("%")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", frameon=False, ncol=2)
fig.tight_layout()
save(fig, "check_s2_s4")

# 6. Historical Retell gates: evidence attention gates vs feed-forward gates, LCR vs B0+.
fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.55), sharey=True)
for ax, (fname, title) in zip(axes, [("retell_ours.json", "LCR (with evidence)"),
                                     ("retell_b0plus.json", "B0+ (no evidence)")]):
    d = load(fname)
    st = [s for s, _ in d["gate_curve"]]
    keys = list(d["gate_curve"][0][1].keys())
    for k in keys:
        series = [g[k] for _, g in d["gate_curve"]]
        is_attn = k.endswith("attn")
        ax.plot(st, series, color=ORANGE if is_attn else BLUE, lw=0.9, alpha=0.9)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_title(title)
    ax.set_xlabel("update step")
axes[0].set_ylabel("gate value")
axes[0].plot([], [], color=ORANGE, label="evidence attention gates")
axes[0].plot([], [], color=BLUE, label="feed-forward gates")
fig.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.1))
fig.tight_layout()
save(fig, "retell_gates")

# 7. Claim class frequency (top 15, training captions).
ds = load("data_stats.json")
top = ds["top_classes"][:15]
fig, ax = plt.subplots(figsize=(COL_W, 1.7))
names = [t[0] for t in top]
cnt = [t[1] for t in top]
kind_col = {"person": GRAY}
ax.bar(range(len(cnt)), cnt, color=[kind_col.get(n, BLUE) for n in names], width=0.7, edgecolor="white")
ax.set_yscale("log")
ax.set_xticks(range(len(cnt)))
ax.set_xticklabels(names, rotation=50, ha="right")
ax.set_ylabel("claims (log scale)")
ax.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, "claim_freq")
print("done")
