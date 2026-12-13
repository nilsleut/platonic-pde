"""Cross-architecture comparison on the v2 stimuli (only models that pass the plausibility check).

Layers do not correspond across architectures, so every layer pair is compared and each pair of
models is summarised by the mean over A's layers of the best-matching layer in B ("best match"),
against the same quantity for weight-shuffled copies of both models.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from platonic_pde.metrics import linear_cka, mutual_knn, partial_rsa, rdm

FEAT = Path("data/features_v2")
OUT = Path("results")
S = np.load("data/stimuli_v2_hist.npz")
N = len(S["nu"])
D_pix = rdm(np.concatenate([S["u_in"].reshape(N, -1), S["v_in"].reshape(N, -1)], 1))


def load(name):
    d = dict(np.load(FEAT / f"{name}.npz"))
    layers = [k[:-6] for k in d if k.endswith("__mean") and not k.startswith("emb") and k != "tagg__mean"]
    return d, layers


METRICS = {
    "cka": lambda X, Y: linear_cka(X, Y),
    "rsa_partial_pixels": lambda X, Y: partial_rsa(rdm(X), rdm(Y), [D_pix]),
    "mutual_knn": lambda X, Y: mutual_knn(X, Y, k=10),
}
PAIRS = [  # (label, trained A, trained B, shuffled A, shuffled B)
    ("Poseidon-B vs DPOT-S", "poseidon-B", "dpot-S", "poseidon-B-shuf0", "dpot-S-shuf0"),
    ("Poseidon-B vs DPOT-Ti", "poseidon-B", "dpot-Ti", "poseidon-B-shuf0", "dpot-Ti-shuf0"),
    ("Poseidon-B vs DPOT-M", "poseidon-B", "dpot-M", "poseidon-B-shuf0", "dpot-S-shuf0"),
    ("DPOT-Ti vs DPOT-S", "dpot-Ti", "dpot-S", "dpot-Ti-shuf0", "dpot-S-shuf0"),
    ("DPOT-S vs DPOT-M", "dpot-S", "dpot-M", "dpot-S-shuf0", "dpot-Ti-shuf0"),
]


def best_match(a, b, metric, pool):
    A, la = load(a)
    B, lb = load(b)
    M = np.array([[METRICS[metric](A[f"{x}__{pool}"], B[f"{y}__{pool}"]) for y in lb] for x in la])
    return float(M.max(1).mean()), M, la, lb


def rel_err(name):
    d = np.load(FEAT / f"{name}.npz")
    tu, tv = S["u_tgt"], S["v_tgt"]
    return float(np.sqrt(((d["pred_u"] - tu) ** 2 + (d["pred_v"] - tv) ** 2).mean() / (tu**2 + tv**2).mean()))


pers = float(np.sqrt(((S["u_in"] - S["u_tgt"]) ** 2 + (S["v_in"] - S["v_tgt"]) ** 2).mean()
                     / (S["u_tgt"] ** 2 + S["v_tgt"] ** 2).mean()))
results = {"persistence_error": pers,
           "errors": {m.stem: rel_err(m.stem) for m in sorted(FEAT.glob("*.npz"))},
           "pairs": {}}
mats = {}
for label, a, b, sa, sb in PAIRS:
    results["pairs"][label] = {}
    for metric in METRICS:
        for pool in ["mean", "grid4"]:
            t, Mt, la, lb = best_match(a, b, metric, pool)
            s, Ms, _, _ = best_match(sa, sb, metric, pool)
            results["pairs"][label][f"{metric}/{pool}"] = {"trained": t, "shuffled": s, "delta": t - s}
            if metric == "cka" and pool == "mean":
                mats[label] = (Mt, Ms, la, lb)
    r = results["pairs"][label]
    print(f"{label:24s} " + "  ".join(f"{k}: {v['trained']:.2f}/{v['shuffled']:.2f}" for k, v in r.items()))

specs = [v for p in results["pairs"].values() for v in p.values()]
results["share_delta_negative"] = float(np.mean([v["delta"] < 0 for v in specs]))
(OUT / "cross_results.json").write_text(json.dumps(results, indent=1))
print("errors:", {k: round(v, 3) for k, v in results["errors"].items()}, "persistence", round(pers, 3))
print("share of specs with trained < shuffled:", results["share_delta_negative"])

# figure: CKA heatmaps, trained vs shuffled, for the headline pair
Mt, Ms, la, lb = mats["Poseidon-B vs DPOT-S"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, M, title in [(axes[0], Mt, "trained"), (axes[1], Ms, "weights shuffled")]:
    im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(lb)), lb, rotation=60); ax.set_yticks(range(len(la)), la)
    ax.set_xlabel("DPOT-S layer"); ax.set_ylabel("Poseidon-B stage"); ax.set_title(f"Linear CKA, {title}")
fig.colorbar(im, ax=axes, shrink=0.8)
fig.savefig(OUT / "fig4_cross_poseidonB_dpotS.png", dpi=150, bbox_inches="tight")

# figure: best-match summary, trained vs shuffled, per pair
labels = list(results["pairs"])
t = [results["pairs"][l]["cka/mean"]["trained"] for l in labels]
s = [results["pairs"][l]["cka/mean"]["shuffled"] for l in labels]
x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.bar(x - 0.2, t, 0.4, label="trained", color="#1f5fbf")
ax.bar(x + 0.2, s, 0.4, label="weights shuffled (control)", color="#b4a7d6")
ax.set_xticks(x, labels, rotation=15); ax.set_ylabel("best-match CKA (mean-pooled)"); ax.set_ylim(0, 1)
ax.set_title("Cross-architecture and within-family similarity vs shuffled controls"); ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig5_cross_summary.png", dpi=150)
