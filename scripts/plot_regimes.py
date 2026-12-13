"""Figure 6: agreement left after removing all three classical descriptions, per stimulus set.

Reads results/pipeline/<set>_seed<k>.json and writes results/fig6_regimes.png.
Poseidon-B vs DPOT-S, spec `<pool>/minus_spectrum_coarse_2dspec`; top panel 4x4-pooled, bottom
panel mean-pooled. Bars = mean over seeds, dots = single seeds. Sized for half a page width
(3.5 in), so the panels are stacked rather than side by side.
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAIR = "poseidon-B vs dpot-S"
SPEC = "minus_spectrum_coarse_2dspec"
DECAYING = ["v2", "spec"]
FORCED = ["forced", "forced_rot", "forced_k21"]
LABELS = {"v2": "v2", "spec": "spec", "forced": "forced", "forced_rot": "forced\nrot", "forced_k21": "forced\nk21"}
SERIES = [("trained", "trained", "#2a78d6"), ("shuffled", "shuffled control", "#eb6834"),
          ("null95", "null 95 %", "#a3a29b")]

vals = defaultdict(lambda: defaultdict(list))  # (set, pool) -> series -> per-seed values
for f in sorted(Path("results/pipeline").glob("*_seed*.json")):
    s = f.stem.rsplit("_seed", 1)[0]
    pair = json.loads(f.read_text())["pairs"][PAIR]
    for pool in ("grid4", "mean"):
        for key, _, _ in SERIES:
            vals[(s, pool)][key].append(pair[f"{pool}/{SPEC}"][key])

sets = [s for s in DECAYING if (s, "grid4") in vals] + [s for s in FORCED if (s, "grid4") in vals]
xs, x = [], 0.0
for i, s in enumerate(sets):
    if i and s in FORCED and sets[i - 1] in DECAYING:
        x += 0.6  # gap between the regimes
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
    ax.set_ylim(0, 0.7 if pool == "grid4" else 0.45)
axes[1].set_xticks(xs, [LABELS[s] for s in sets])
dec = xs[[i for i, s in enumerate(sets) if s in DECAYING]]
frc = xs[[i for i, s in enumerate(sets) if s in FORCED]]
for grp, text in [(dec, "decaying"), (frc, "forced")]:
    if len(grp):
        axes[0].text(grp.mean(), 1.02, text, ha="center", va="bottom", color="#55544e",
                     transform=axes[0].get_xaxis_transform())
fig.suptitle("Beyond classical descriptions, models\nconverge only in forced turbulence", fontsize=10,
             x=0.02, y=0.995, ha="left")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.0, 0.915), ncol=3,
           frameon=False, handlelength=1.0, handletextpad=0.4, columnspacing=0.9)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig("results/fig6_regimes.png", dpi=300)
print("saved results/fig6_regimes.png", sets)
