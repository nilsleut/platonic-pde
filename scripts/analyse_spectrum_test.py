"""Spectrum test: do models agree on flow structure, or only on the energy spectrum?

Stimuli: groups of siblings that start from the same 2D spectrum with random phases.
Three measures, for every model found in data/features_spec:
(a) group R^2 per layer: share of representational variance explained by group membership.
    Near 1 = the model barely distinguishes siblings (it sees mostly the spectrum).
(b) structure agreement: best-match CKA between two models after subtracting each group's mean
    (only within-group, i.e. structural, variation is left), vs the same for shuffled controls
    and vs a permutation null that breaks sibling correspondence within groups.
(c) the same as (b) without centering, for reference.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from platonic_pde.metrics import linear_cka

FEAT = Path("data/features_spec")
S = np.load("data/stimuli_spec.npz")
grp = S["group"]
N = len(grp)
G = np.unique(grp)


def layers(d):
    return [k[:-6] for k in d if k.endswith("__mean") and not k.startswith(("emb", "tagg"))]


def center(X):
    X = X.astype(np.float64).copy()
    for g in G:
        X[grp == g] -= X[grp == g].mean(0)
    return X


def group_r2(X):
    X = X.astype(np.float64)
    tot = ((X - X.mean(0)) ** 2).sum()
    within = ((center(X)) ** 2).sum()
    return float(1 - within / tot)


def radial_spectrum(u, v, nbins=32):
    n = u.shape[-1]
    ek = (np.abs(np.fft.fft2(u)) ** 2 + np.abs(np.fft.fft2(v)) ** 2) / n**4
    k = np.fft.fftfreq(n, 1 / n)
    kr = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2).astype(int)
    return np.stack([np.bincount(kr.ravel(), weights=e.ravel(), minlength=nbins)[1:nbins] for e in ek])


models = {f.stem: dict(np.load(f)) for f in sorted(FEAT.glob("*.npz"))}
out = {"n": int(N), "groups": int(len(G))}

# stimulus check: how much of the input spectrum (and of raw pixels) is group-determined?
spec = np.log(radial_spectrum(S["u_in"], S["v_in"]) + 1e-14)
pix = np.concatenate([S["u_in"].reshape(N, -1), S["v_in"].reshape(N, -1)], 1)
out["stimulus_group_r2"] = {"log_spectrum": group_r2(spec), "pixels": group_r2(pix)}
tu, tv = S["u_tgt"], S["v_tgt"]
den = (tu**2 + tv**2).mean()
out["persistence_error"] = float(np.sqrt(((S["u_in"] - tu) ** 2 + (S["v_in"] - tv) ** 2).mean() / den))
out["errors"] = {m: float(np.sqrt(((d["pred_u"] - tu) ** 2 + (d["pred_v"] - tv) ** 2).mean() / den))
                 for m, d in models.items()}
print("stimulus group R2:", out["stimulus_group_r2"], "| persistence", round(out["persistence_error"], 3))
print("errors:", {k: round(v, 3) for k, v in out["errors"].items()})

# (a) group R^2 per model
out["group_r2"] = {m: {L: group_r2(d[f"{L}__mean"]) for L in layers(d)} for m, d in models.items()}
for m, r in out["group_r2"].items():
    print(f"group R2 {m:20s}", " ".join(f"{v:.2f}" for v in r.values()))


# (b)/(c) agreement
def best(A, B, centred, perm=None):
    vals = []
    for x in layers(A):
        X = A[f"{x}__mean"]
        X = center(X) if centred else X
        row = []
        for y in layers(B):
            Y = B[f"{y}__mean"]
            Y = center(Y) if centred else Y
            if perm is not None:
                Y = Y[perm]
            row.append(linear_cka(X, Y))
        vals.append(max(row))
    return float(np.mean(vals))


def within_group_perm(rng):
    p = np.arange(N)
    for g in G:
        idx = np.where(grp == g)[0]
        p[idx] = rng.permutation(idx)
    return p


trained = [m for m in models if "shuf" not in m]
pairs = [(a, b) for a, b in combinations(trained, 2) if a.split("-")[0] != b.split("-")[0]]
pairs += [(a, b) for a, b in combinations(trained, 2) if a.split("-")[0] == b.split("-")[0]]
n_perm = int(sys.argv[1]) if len(sys.argv) > 1 else 50
rng = np.random.default_rng(0)
out["pairs"] = {}
for a, b in pairs:
    sa, sb = f"{a}-shuf0" if f"{a}-shuf0" in models else None, f"{b}-shuf0" if f"{b}-shuf0" in models else None
    if sa is None:
        sa = next((m for m in models if m.startswith(a.split("-")[0]) and "shuf" in m), None)
    if sb is None:
        sb = next((m for m in models if m.startswith(b.split("-")[0]) and "shuf" in m and m != sa), None)
    r = {"raw_trained": best(models[a], models[b], False),
         "structure_trained": best(models[a], models[b], True)}
    if sa and sb:
        r["raw_shuffled"] = best(models[sa], models[sb], False)
        r["structure_shuffled"] = best(models[sa], models[sb], True)
        r["controls"] = [sa, sb]
    null = [best(models[a], models[b], True, within_group_perm(rng)) for _ in range(n_perm)]
    r["structure_null_mean"] = float(np.mean(null))
    r["structure_null_95"] = float(np.quantile(null, 0.95))
    r["p_structure"] = float((1 + np.sum(np.array(null) >= r["structure_trained"])) / (1 + n_perm))
    out["pairs"][f"{a} vs {b}"] = r
    print(f"{a:12s} vs {b:12s} raw {r['raw_trained']:.2f} (ctrl {r.get('raw_shuffled', float('nan')):.2f}) | "
          f"structure {r['structure_trained']:.2f} (ctrl {r.get('structure_shuffled', float('nan')):.2f}, "
          f"null 95% {r['structure_null_95']:.2f}, p={r['p_structure']:.3f})", flush=True)

Path("results/spectrum_test.json").write_text(json.dumps(out, indent=1))
