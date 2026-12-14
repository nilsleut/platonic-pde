"""Figure 6: agreement left after removing all three classical descriptions, per stimulus set.

Usage: python scripts/plot_regimes.py [RESULT_DIR] [--row ROW] [--out PNG] [--title TEXT]
Defaults: RESULT_DIR results/pipeline, ROW minus_spectrum_coarse_2dspec, PNG results/fig6_regimes.png.
Reads RESULT_DIR/<set>_seed<k>.json. Groups: decaying (v2, spec),
decaying, matched (decay_matched: the forced protocol without forcing), forced (forced, rot, k21).
Poseidon-B vs DPOT-S, spec `<pool>/minus_spectrum_coarse_2dspec`; top panel 4x4-pooled, bottom
panel mean-pooled. Bars = mean over seeds, dots = single seeds. Sized for half a page width
(3.5 in), so the panels are stacked rather than side by side.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAIR = "poseidon-B vs dpot-S"
ap = argparse.ArgumentParser()
ap.add_argument("result_dir", nargs="?", default="results/pipeline")
ap.add_argument("--row", default="minus_spectrum_coarse_2dspec")
ap.add_argument("--out", default="results/fig6_regimes.png")
ap.add_argument("--title", default="Agreement left after removing all\nthree classical descriptions")
args = ap.parse_args()
SPEC = args.row
DECAYING = ["v2", "spec"]
MATCHED = ["decay_matched"]
FORCED = ["forced", "forced_rot", "forced_k21"]
GROUPS = [(DECAYING, "decaying"), (MATCHED, "decaying,\nmatched"), (FORCED, "forced")]
# short tick labels; the group headings above the panels name the regime
LABELS = {"v2": "v2", "spec": "spec", "decay_matched": "matched", "forced": "(1,1)",
          "forced_rot": "rot", "forced_k21": "k21"}
SERIES = [("trained", "trained", "#2a78d6"), ("shuffled", "shuffled control", "#eb6834"),
          ("null95", "null 95 %", "#a3a29b")]

vals = defaultdict(lambda: defaultdict(list))  # (set, pool) -> series -> per-seed values
for f in sorted(Path(args.result_dir).glob("*_seed*.json")):
    s = f.stem.rsplit("_seed", 1)[0]
    pair = json.loads(f.read_text())["pairs"][PAIR]
    for pool in ("grid4", "mean"):
        for key, _, _ in SERIES:
            vals[(s, pool)][key].append(pair[f"{pool}/{SPEC}"][key])

sets, xs, x = [], [], 0.0
for members, _ in GROUPS:
    present = [s for s in members if (s, "grid4") in vals]
    if present and sets:
        x += 0.6  # gap between the groups
    for s in present:
        sets.append(s)
        xs.append(x)
        x += 1.0
xs = np.array(xs)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9})
fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.9), sharex=True)
w = 0.27
rng = np.random.default_rng(0)
for ax, pool, name in [(axes[0], "grid4", "4x4-pooled"), (axes[1], "mean", "mean-pooled")]:
    for j, (key, label, color) in enumerate(SERIES):
        off = (j - 1) * w
        means = [np.mean(vals[(s, pool)][key]) for s in sets]
        ax.bar(xs + off, means, w, color=color, edgecolor="white", linewidth=1, label=label, zorder=2)
        for xi, s in zip(xs, sets):
            seeds = vals[(s, pool)][key]
            ax.scatter(xi + off + rng.uniform(-0.05, 0.05, len(seeds)), seeds, s=9, color="#222222",
                       linewidths=0, zorder=3)
    ax.set_ylabel(f"CKA left, {name}")
    ax.grid(axis="y", color="#e4e3df", linewidth=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    top = max(max(max(v) for v in vals[(s, pool)].values()) for s in sets)
    ax.set_ylim(0, max(0.7 if pool == "grid4" else 0.45, np.ceil(top * 10 + 0.5) / 10))
axes[1].set_xticks(xs, [LABELS[s] for s in sets])
for members, text in GROUPS:
    grp = xs[[i for i, s in enumerate(sets) if s in members]]
    if len(grp):
        axes[0].text(grp.mean(), 1.02, text, ha="center", va="bottom", color="#55544e",
                     transform=axes[0].get_xaxis_transform())
fig.suptitle(args.title, fontsize=10,
             x=0.02, y=0.995, ha="left")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.0, 0.915), ncol=3,
           frameon=False, handlelength=1.0, handletextpad=0.4, columnspacing=0.9)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(args.out, dpi=300)
print("saved", args.out, SPEC, sets)
