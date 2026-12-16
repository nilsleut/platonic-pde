"""Figures for the paper (paper/figures/*.pdf), plotted only from existing results in results/analysis/.

  python scripts/paper_figures.py [--out paper/figures]

(a) fig_decomposition: raw agreement and stepwise linear removal, seeds 0-2, with the classical surrogate
    (results/analysis/pcs_10_40_20, lin_surrogate_2dspec)
(b) fig_prereg: trained value against the 20 surrogate draws, pre-registered test 1 and Test 2, seeds 3-5
    (prereg, prereg_surrogate, sf, sf_surrogate)
(c) fig_third: Test 3, gap trained - surrogate per case, per MPP adapter variant
    (third, third_surrogate, third_V3/V4/V6 and their _surrogate)
(d) fig_kernel: cross-validated kernel removal against kernel width, seed 0, with the surrogate at width x1
    (cv_width05, cv, cv_width2, cv_surrogate; linear removal from pcs_10_40_20 for reference)
All panels: Poseidon-B vs DPOT-S (or MPP-B vs the two) best-match linear CKA, 4x4 pooling.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="paper/figures")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
A = Path("results/analysis")
P = "poseidon-B vs dpot-S"

# colours: first three slots of a CVD-validated categorical palette, null in neutral grey
TRAINED, SHUFFLED, SURR, NULL, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "pdf.fonttype": 42,
                     "font.family": "DejaVu Sans"})
W = 6.5  # TMLR text width in inches


def j(p):
    return json.loads(Path(p).read_text())


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.5)


SETS = ["v2", "spec", "decay_matched", "forced", "forced_rot", "forced_k21"]
LAB = {"v2": "v2", "spec": "spec", "decay_matched": "dm", "forced": "f", "forced_rot": "f-rot", "forced_k21": "f-k21"}
FULL = {"v2": "v2", "spec": "spec", "decay_matched": "decay_matched", "forced": "forced", "forced_rot": "forced_rot",
        "forced_k21": "forced_k21"}
STEPS = ["raw", "minus_spectrum", "minus_spectrum_and_coarse", "minus_spectrum_coarse_2dspec"]
STEPLAB = ["raw", "−spec.", "−coarse", "−2D\nspec."]

# ---------------------------------------------------------------- (a)
v = {s: {st: {f: [j(A / f"pcs_10_40_20/{s}_seed{k}.json")["pairs"][P][f"grid4/{st}"][f] for k in range(3)]
              for f in ("trained", "shuffled", "null95")} for st in STEPS} for s in SETS}
sur = {s: [j(A / f"lin_surrogate_2dspec/{s}_seed{k}.json")["pairs"][P]["grid4/minus_spectrum_coarse_2dspec"]["trained"]
           for k in range(3)] for s in SETS}
fig, axes = plt.subplots(1, 3, figsize=(W, 2.45), gridspec_kw={"width_ratios": [1, 1, 1.55]})
x = np.arange(4)
for ax, group, title in [(axes[0], ["v2", "spec"], "Early decaying (v2, spec)"),
                         (axes[1], ["decay_matched", "forced", "forced_rot", "forced_k21"], "Late-time (4 sets)")]:
    for f, c, ls, lab in [("trained", TRAINED, "-", "trained"), ("shuffled", SHUFFLED, "--", "shuffled control"),
                          ("null95", NULL, ":", "null 95 %")]:
        m = [np.mean([np.mean(v[s][st][f]) for s in group]) if v[group[0]][st][f][0] is not None else np.nan for st in STEPS]
        ax.plot(x, m, ls, color=c, lw=2, marker="o", ms=4, label=lab, zorder=3)
    ms = np.mean([np.mean(sur[s]) for s in group])
    ax.plot([3], [ms], "D", color=SURR, ms=6, mec="white", mew=1, label="classical surrogate", zorder=4)
    ax.set_xticks(x, STEPLAB)
    ax.set_ylim(0, 1)
    ax.set_title(title, loc="left")
    style(ax)
axes[0].set_ylabel("best-match linear CKA (4×4)")
ax = axes[2]
xs = np.arange(len(SETS))
w = 0.2
for i, (vals, c, lab) in enumerate([({s: v[s][STEPS[-1]]["trained"] for s in SETS}, TRAINED, "trained"),
                                    ({s: sur[s] for s in SETS}, SURR, "classical surrogate"),
                                    ({s: v[s][STEPS[-1]]["shuffled"] for s in SETS}, SHUFFLED, "shuffled control"),
                                    ({s: v[s][STEPS[-1]]["null95"] for s in SETS}, NULL, "null 95 %")]):
    off = (i - 1.5) * w
    ax.bar(xs + off, [np.mean(vals[s]) for s in SETS], w * 0.9, color=c, label=lab, zorder=2)
    for xi, s in zip(xs, SETS):
        ax.scatter(np.full(3, xi + off), vals[s], s=5, color=INK, linewidths=0, zorder=3)
ax.set_xticks(xs, [LAB[s] for s in SETS])
ax.set_ylim(0, 0.7)
ax.set_title("After removing all three descriptions", loc="left")
style(ax)
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(OUT / "fig_decomposition.pdf")
plt.close(fig)

# ---------------------------------------------------------------- (b)
MAIN = [(s, k) for s in ("decay_matched", "forced") for k in (3, 4, 5)]
CASELAB = [f"{'dm' if s == 'decay_matched' else 'f'}{k}" for s, k in MAIN]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True)
rng = np.random.default_rng(0)
for ax, (real, surd, row, title) in zip(axes, [
        ("prereg", "prereg_surrogate", "minus_spectrum_coarse_2dspec", "Pre-registered test: three descriptions removed"),
        ("sf", "sf_surrogate", "minus_all4", "Test 2: four description blocks removed")]):
    gaps = []
    for i, (s, k) in enumerate(MAIN):
        t = j(A / f"{real}/{s}_seed{k}.json")["pairs"][P][f"grid4/{row}"]["trained"]
        d = np.array(j(A / f"{surd}/{s}_seed{k}.json")["surrogate_draws"][P][f"grid4/{row}"])
        q = np.quantile(d, 0.95)
        gaps.append(t - d.mean())
        ax.scatter(i + rng.uniform(-0.12, 0.12, d.size), d, s=7, color=SURR, alpha=0.8, linewidths=0, zorder=2,
                   label="surrogate draws (20)" if i == 0 else None)
        ax.plot([i - 0.22, i + 0.22], [q, q], color=INK2, lw=1, zorder=3, label="surrogate 95th pct." if i == 0 else None)
        ax.plot([i], [t], "D", color=TRAINED, ms=6, mec="white", mew=1, zorder=4, label="trained" if i == 0 else None)
    ax.axvline(2.5, color=GRID, lw=0.8)
    ax.set_xticks(range(6), CASELAB)
    ax.set_title(title, loc="left")
    ax.text(0.98, 0.04, f"mean gap {np.mean(gaps):.3f}", transform=ax.transAxes, ha="right", va="bottom", color=INK2)
    style(ax)
axes[0].set_ylim(0.3, 0.65)
axes[0].set_ylabel("best-match linear CKA (4×4)")
for ax in axes:
    ax.set_xlabel("case (dm = decay_matched, f = forced; seed)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig(OUT / "fig_prereg.pdf")
plt.close(fig)

# ---------------------------------------------------------------- (c)
VARS = [("V3", "third_V3", "128 px\n10 fr., 4 f."), ("V4", "third_V4", "128 px\n10 fr., 2 f."),
        ("V6", "third_V6", "128 px\n4 fr., 4 f."), ("V8", "third", "256 px\n10 fr., 4 f.")]
ref = np.mean([j(A / f"prereg/{s}_seed{k}.json")["pairs"][P]["grid4/minus_spectrum_coarse_2dspec"]["trained"]
               - np.mean(j(A / f"prereg_surrogate/{s}_seed{k}.json")["surrogate_draws"][P]["grid4/minus_spectrum_coarse_2dspec"])
               for s, k in MAIN])
fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True)
for ax, pair, title in [(axes[0], "mpp-B vs poseidon-B", "MPP-AViT-B vs Poseidon-B"),
                        (axes[1], "mpp-B vs dpot-S", "MPP-AViT-B vs DPOT-S")]:
    for i, (V, base, lab) in enumerate(VARS):
        g, above = [], []
        for s, k in MAIN:
            t = j(A / f"{base}/{s}_seed{k}.json")["pairs"][pair]["grid4/minus_spectrum_coarse_2dspec"]["trained"]
            d = np.array(j(A / f"{base}_surrogate/{s}_seed{k}.json")["surrogate_draws"][pair]["grid4/minus_spectrum_coarse_2dspec"])
            g.append(t - d.mean()); above.append(t > np.quantile(d, 0.95))
        xx = i + np.linspace(-0.2, 0.2, 6)
        for xi, gi, a in zip(xx, g, above):
            ax.plot([xi], [gi], "o", ms=5, color=TRAINED if a else "white", mec=TRAINED, mew=1.2, zorder=3)
        ax.plot([i - 0.28, i + 0.28], [np.mean(g)] * 2, color=INK, lw=1.5, zorder=4)
        ax.text(i, -0.045, f"{sum(above)}/6", ha="center", va="top", color=INK2)
    ax.axhline(0.05, color=INK2, lw=1, ls="--", zorder=1)
    ax.axhline(ref, color=SURR, lw=1, ls=":", zorder=1)
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    ax.set_xticks(range(4), [f"{V}\n{lab}" for V, _, lab in VARS])
    ax.set_title(title, loc="left")
    style(ax)
axes[0].set_ylim(-0.075, 0.17)
axes[0].set_ylabel("trained − surrogate mean")
axes[1].text(3.45, 0.05, "threshold 0.05", ha="right", va="bottom", color=INK2)
axes[1].text(3.45, ref, f"Poseidon-B vs DPOT-S ({ref:.3f})", ha="right", va="bottom", color=INK2)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], ls="", marker="o", color=TRAINED, ms=5), Line2D([], [], ls="", marker="o", mfc="white", mec=TRAINED, ms=5),
            Line2D([], [], color=INK, lw=1.5)],
           ["case above surrogate 95th pct.", "case not above", "mean over 6 cases"],
           loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig(OUT / "fig_third.pdf")
plt.close(fig)

# ---------------------------------------------------------------- (d)
WIDTHS = [(0.5, "cv_width05"), (1.0, "cv"), (2.0, "cv_width2")]
fig, axes = plt.subplots(1, 6, figsize=(W, 2.3), sharey=True)
for ax, s in zip(axes, SETS):
    for f, c, ls, lab in [("trained", TRAINED, "-", "trained"), ("shuffled", SHUFFLED, "--", "shuffled control"),
                          ("null95", NULL, ":", "null 95 %")]:
        ax.plot([w for w, _ in WIDTHS], [j(A / f"{d}/{s}_seed0.json")["pairs"][P]["grid4/minus_all_cv_kernel"][f] for _, d in WIDTHS],
                ls, color=c, lw=2, marker="o", ms=3.5, label=lab, zorder=3)
    su = j(A / f"cv_surrogate/{s}_seed0.json")["pairs"][P]["grid4/minus_all_cv_kernel"]["trained"]
    ax.plot([1.0], [su], "D", color=SURR, ms=5.5, mec="white", mew=1, zorder=4, label="classical surrogate (×1 only)")
    lin = j(A / f"pcs_10_40_20/{s}_seed0.json")["pairs"][P]["grid4/minus_spectrum_coarse_2dspec"]["trained"]
    ax.axhline(lin, color=INK2, lw=0.8, ls=(0, (1, 2)), zorder=1, label="linear removal (trained)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.5, 1, 2], ["×½", "×1", "×2"])
    ax.minorticks_off()
    ax.set_title(FULL[s], loc="left", fontsize=7.5)
    ax.set_ylim(0, 1)
    style(ax)
axes[0].set_ylabel("CKA after CV kernel removal")
fig.text(0.5, 0.02, "RBF kernel width (multiple of default)", ha="center", color=INK)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0.05, 1, 0.80))
fig.savefig(OUT / "fig_kernel.pdf")
plt.close(fig)
print("saved", sorted(p.name for p in OUT.glob("*.pdf")))
