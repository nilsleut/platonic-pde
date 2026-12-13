"""Pilot analysis: does pretraining make Poseidon-T and Poseidon-B converge beyond what
architecture and input statistics alone explain? Writes results/pilot_results.json and figures."""
import json
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from platonic_pde.extract import POSEIDON_LAYERS
from platonic_pde.metrics import bootstrap_ci, linear_cka, mutual_knn, partial_rsa, rdm, rsa

FEAT = Path("data/features")
OUT = Path("results")
OUT.mkdir(exist_ok=True)
LAYERS = list(POSEIDON_LAYERS)
S = np.load("data/stimuli_pilot.npz")
N = len(S["nu"])


def load(name):
    return dict(np.load(FEAT / f"poseidon-{name}.npz"))


models = {m: load(m) for m in ["T", "B", "T-rand0", "T-rand1", "T-rand2", "B-rand0", "T-shuf0", "T-shuf1", "B-shuf0"]
          if (FEAT / f"poseidon-{m}.npz").exists()}
if (FEAT / "poseidon-L.npz").exists():
    models["L"] = load("L")

# ---------------------------------------------------------------- control and physics RDMs
x_in = np.concatenate([S["u_in"].reshape(N, -1), S["v_in"].reshape(N, -1)], axis=1)


def radial_spectrum(u, v, nbins=32):
    n = u.shape[-1]
    ek = (np.abs(np.fft.fft2(u)) ** 2 + np.abs(np.fft.fft2(v)) ** 2) / n**4
    k = np.fft.fftfreq(n, 1 / n)
    kr = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2).astype(int)
    return np.stack([np.bincount(kr.ravel(), weights=e.ravel(), minlength=nbins)[1:nbins] for e in ek])


spec = np.log(radial_spectrum(S["u_in"], S["v_in"]) + 1e-12)
D_pix = rdm(x_in)
D_spec = rdm(spec, "euclidean")
lognu = np.log10(S["nu"])
fam = (S["family"] == "gauss").astype(float)
D_phys = {
    "viscosity": np.abs(lognu[:, None] - lognu[None, :]),
    "family": np.abs(fam[:, None] - fam[None, :]),
    "energy": np.abs(np.log(S["energy"])[:, None] - np.log(S["energy"])[None, :]),
    "enstrophy": np.abs(np.log(S["enstrophy"])[:, None] - np.log(S["enstrophy"])[None, :]),
}

# ---------------------------------------------------------------- metric zoo (multiverse axes)
METRICS = {
    "cka": lambda X, Y: linear_cka(X, Y),
    "cka_debiased": lambda X, Y: linear_cka(X, Y, debiased=True),
    "rsa": lambda X, Y: rsa(rdm(X), rdm(Y)),
    "rsa_partial_input": lambda X, Y: partial_rsa(rdm(X), rdm(Y), [D_pix, D_spec]),
    "mutual_knn": lambda X, Y: mutual_knn(X, Y, k=10),
}
POOLS = ["mean", "grid4"]
PAIRS = {
    "trained T vs trained B": ("T", "B"),
    "untrained T vs untrained T (seeds 0,1)": ("T-rand0", "T-rand1"),
    "untrained T vs untrained B": ("T-rand2", "B-rand0"),
    "trained T vs untrained T": ("T", "T-rand0"),
    "shuffled T vs shuffled B": ("T-shuf0", "B-shuf0"),
    "shuffled T vs shuffled T (seeds 0,1)": ("T-shuf0", "T-shuf1"),
}
if "L" in models:
    PAIRS["trained B vs trained L"] = ("B", "L")
    PAIRS["trained T vs trained L"] = ("T", "L")


def f(m, layer, pool):
    return models[m][f"{layer}__{pool}"]


results = {"n_stimuli": int(N), "layers": LAYERS, "pairs": {}, "multiverse": [], "physics": {}, "h3": {}}

# 1) layerwise similarity for every pair, metric, pooling
for (pname, (a, b)), metric, pool in product(PAIRS.items(), METRICS, POOLS):
    vals = [METRICS[metric](f(a, L, pool), f(b, L, pool)) for L in LAYERS]
    results["pairs"].setdefault(pname, {}).setdefault(metric, {})[pool] = vals
    print(f"{pname:42s} {metric:18s} {pool:6s}", " ".join(f"{v:.2f}" for v in vals), flush=True)

# 2) bootstrap CIs for the headline metric (linear CKA, mean pooling)
ci = {}
for pname, (a, b) in PAIRS.items():
    ci[pname] = [bootstrap_ci(METRICS["cka"], f(a, L, "mean"), f(b, L, "mean"), n_boot=200) for L in LAYERS]
results["cka_mean_ci"] = ci

# 3) multiverse: trained-vs-trained minus the matched untrained baseline, per spec
for metric, pool, L in product(METRICS, POOLS, LAYERS):
    i = LAYERS.index(L)
    trained = results["pairs"]["trained T vs trained B"][metric][pool][i]
    for bname, bpair in [("fresh init", "untrained T vs untrained B"), ("shuffled weights", "shuffled T vs shuffled B")]:
        base = results["pairs"][bpair][metric][pool][i]
        results["multiverse"].append({"metric": metric, "pool": pool, "layer": L, "baseline": bname,
                                      "trained": trained, "untrained": base, "delta": trained - base})

# 4) physics alignment: RSA of each layer with physical-parameter RDMs (pixel RDM partialled out)
for m in models:
    results["physics"][m] = {}
    for q, Dq in D_phys.items():
        results["physics"][m][q] = [partial_rsa(rdm(f(m, L, "mean")), Dq, [D_pix]) for L in LAYERS]
results["physics"]["input_spectrum"] = {q: partial_rsa(D_spec, Dq, [D_pix]) for q, Dq in D_phys.items()}

# 5) H3 pilot: per condition, does T-B agreement track prediction error?
def rel_err(m, idx):
    pu, pv = models[m]["pred_u"][idx], models[m]["pred_v"][idx]
    tu, tv = S["u_tgt"][idx], S["v_tgt"][idx]
    return float(np.sqrt(((pu - tu) ** 2 + (pv - tv) ** 2).mean() / (tu**2 + tv**2).mean()))


conds = []
for fam_name, nu in sorted(set(zip(S["family"], S["nu"]))):
    idx = np.where((S["family"] == fam_name) & (S["nu"] == nu))[0]
    row = {"family": str(fam_name), "nu": float(nu),
           "err_T": rel_err("T", idx), "err_B": rel_err("B", idx)}
    for L in ["enc3", "dec3"]:
        row[f"cka_TB_{L}"] = linear_cka(f("T", L, "mean")[idx], f("B", L, "mean")[idx])
        row[f"cka_base_{L}"] = linear_cka(f("T-rand2", L, "mean")[idx], f("B-rand0", L, "mean")[idx])
    conds.append(row)
results["h3"]["conditions"] = conds
err = [0.5 * (c["err_T"] + c["err_B"]) for c in conds]
for L in ["enc3", "dec3"]:
    rho = spearmanr([c[f"cka_TB_{L}"] for c in conds], err).statistic
    results["h3"][f"spearman_agreement_vs_error_{L}"] = float(rho)

(OUT / "pilot_results.json").write_text(json.dumps(results, indent=1))

# ---------------------------------------------------------------- figures
colors = {"trained T vs trained B": "#1f5fbf", "trained B vs trained L": "#0b8a6f", "trained T vs trained L": "#6aa84f",
          "untrained T vs untrained T (seeds 0,1)": "#999999", "untrained T vs untrained B": "#555555",
          "trained T vs untrained T": "#d9822b", "shuffled T vs shuffled B": "#b4a7d6",
          "shuffled T vs shuffled T (seeds 0,1)": "#8e7cc3"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=False)
for ax, metric, title in [(axes[0], "cka", "Linear CKA (mean-pooled)"),
                          (axes[1], "rsa_partial_input", "Partial RSA, input pixels + spectrum removed")]:
    for pname in PAIRS:
        vals = results["pairs"][pname][metric]["mean"]
        ax.plot(LAYERS, vals, marker="o", label=pname, color=colors.get(pname))
        if metric == "cka":
            lo, hi = np.array(ci[pname]).T
            ax.fill_between(LAYERS, lo, hi, color=colors.get(pname), alpha=0.15)
    ax.set_title(title); ax.set_xlabel("Poseidon stage"); ax.grid(alpha=0.3)
axes[0].set_ylabel("similarity between models")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=7.5, loc="lower center", ncol=4, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(OUT / "fig1_convergence_by_stage.png", dpi=150)

mv = sorted(results["multiverse"], key=lambda r: r["delta"])
fig, ax = plt.subplots(figsize=(10, 3.4))
cmap = {m: c for m, c in zip(METRICS, ["#1f5fbf", "#6fa8dc", "#d9822b", "#cc0000", "#0b8a6f"])}
ax.scatter(range(len(mv)), [r["delta"] for r in mv], c=[cmap[r["metric"]] for r in mv],
           marker="o", s=[18 if r["pool"] == "mean" else 30 for r in mv], alpha=0.8)
ax.axhline(0, color="k", lw=0.8)
for m, c in cmap.items():
    ax.scatter([], [], c=c, label=m)
ax.legend(fontsize=7, ncol=5, loc="upper left")
ax.set_ylabel("trained − untrained similarity"); ax.set_xlabel(f"{len(mv)} analysis specifications (metric × pooling × stage × baseline), sorted")
neg = np.mean([r["delta"] < 0 for r in mv if r["layer"] != "emb"])
results["multiverse_share_negative_excl_emb"] = float(neg)
(OUT / "pilot_results.json").write_text(json.dumps(results, indent=1))
ax.set_title(f"Multiverse: trained T–B similarity minus control similarity ({neg:.0%} of non-embedding specs below 0)")
fig.tight_layout(); fig.savefig(OUT / "fig2_multiverse.png", dpi=150)

fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
for ax, q in zip(axes, D_phys):
    for m in models:
        if "shuf" in m and m != "T-shuf0":
            continue
        style = "-" if ("rand" not in m and "shuf" not in m) else ":"
        ax.plot(LAYERS, results["physics"][m][q], style, marker=".", label=m)
    ax.axhline(results["physics"]["input_spectrum"][q], color="k", lw=0.8, ls="--", label="input spectrum")
    ax.set_title(f"alignment with {q}"); ax.tick_params(axis="x", rotation=60); ax.grid(alpha=0.3)
axes[0].set_ylabel("partial RSA (pixels removed)"); axes[-1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "fig3_physics_alignment.png", dpi=150)
print("H3:", {k: v for k, v in results["h3"].items() if k.startswith("spearman")})
