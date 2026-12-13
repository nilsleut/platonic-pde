"""How much of the cross-model agreement do classical reduced descriptions of the flow explain?

On the spectrum-matched stimuli, for Poseidon-B vs DPOT-S/M and their shuffled controls:
- mean-pooled features vs the log energy spectrum (translation-invariant description),
- 4x4-pooled features vs the coarse-grained input field (spatial description),
- agreement left after removing each description (group-centring removes the spectrum;
  regression on the top 60 principal components of the coarse field removes the coarse field),
  against shuffled controls and a within-group permutation null.
Writes results/baseline_decomposition.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

from platonic_pde.metrics import linear_cka
from platonic_pde.ns2d import Grid, vorticity_from_velocity

S = np.load("data/stimuli_spec.npz")
grp = S["group"]
G = np.unique(grp)
N = len(grp)
rng = np.random.default_rng(0)
N_PERM = 30


def center(X):
    X = X.astype(np.float64).copy()
    for g in G:
        X[grp == g] -= X[grp == g].mean(0)
    return X


def resid(X, Z):
    Z1 = np.column_stack([Z, np.ones(len(Z))])
    beta, *_ = np.linalg.lstsq(Z1, X, rcond=None)
    return X - Z1 @ beta


def perm():
    p = np.arange(N)
    for g in G:
        i = np.where(grp == g)[0]
        p[i] = rng.permutation(i)
    return p


def radial_spectrum(u, v, nbins=32):
    n = u.shape[-1]
    ek = (np.abs(np.fft.fft2(u)) ** 2 + np.abs(np.fft.fft2(v)) ** 2) / n**4
    k = np.fft.fftfreq(n, 1 / n)
    kr = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2).astype(int)
    return np.stack([np.bincount(kr.ravel(), weights=e.ravel(), minlength=nbins)[1:nbins] for e in ek])


def coarse(fields, s=4):
    return np.concatenate([Fn.adaptive_avg_pool2d(torch.from_numpy(np.asarray(f, np.float32))[:, None], s)
                           .reshape(N, -1).numpy() for f in fields], 1)


g = Grid(128)
w_in = vorticity_from_velocity(S["u_in"].astype(float), S["v_in"].astype(float), g)
spec = np.log(radial_spectrum(S["u_in"], S["v_in"]) + 1e-14)
coarse_in = center(coarse([S["u_in"], S["v_in"], w_in]))
U, s, _ = np.linalg.svd(coarse_in - coarse_in.mean(0), full_matrices=False)
Zc = U[:, :60] * s[:60]

F = {m.stem: dict(np.load(m)) for m in Path("data/features_spec").glob("*.npz")}


def lay(d, pool):
    return [k[: -len(pool) - 2] for k in d if k.endswith(f"__{pool}") and not k.startswith(("emb", "tagg"))]


def best(A, B, pool, prep, p=None):
    vals = []
    for x in lay(A, pool):
        X = prep(A[f"{x}__{pool}"])
        row = []
        for y in lay(B, pool):
            Y = prep(B[f"{y}__{pool}"])
            row.append(linear_cka(X, Y[p] if p is not None else Y))
        vals.append(max(row))
    return float(np.mean(vals))


out = {"describe_by": {}, "pairs": {}}
for m, d in F.items():
    out["describe_by"][m] = {
        "spectrum_cka_mean_pool": max(linear_cka(d[f"{l}__mean"], spec) for l in lay(d, "mean")),
        "coarse_field_cka_grid4": max(linear_cka(center(d[f"{l}__grid4"]), coarse_in) for l in lay(d, "grid4")),
    }
preps = {
    "mean_pool_raw": ("mean", lambda X: X),
    "mean_pool_minus_spectrum": ("mean", center),
    "grid4_raw": ("grid4", lambda X: X),
    "grid4_minus_spectrum": ("grid4", center),
    "grid4_minus_spectrum_and_coarse_field": ("grid4", lambda X: resid(center(X), Zc)),
}
for m, v in out["describe_by"].items():
    print(f"{m:18s} spectrum (mean pool) {v['spectrum_cka_mean_pool']:.2f}   coarse field (grid4) {v['coarse_field_cka_grid4']:.2f}")
targets = sys.argv[1].split(",") if len(sys.argv) > 1 else ["dpot-S", "dpot-M"]
for b in targets:
    r = {}
    for name, (pool, prep) in preps.items():
        t = best(F["poseidon-B"], F[b], pool, prep)
        c = best(F["poseidon-B-shuf0"], F[f"{b}-shuf0"], pool, prep)
        null = [best(F["poseidon-B"], F[b], pool, prep, perm()) for _ in range(N_PERM)] if "minus" in name else []
        r[name] = {"trained": t, "shuffled": c, "null95": float(np.quantile(null, 0.95)) if null else None}
        print(f"Poseidon-B vs {b:6s} {name:40s} trained {t:.2f}  shuffled {c:.2f}"
              + (f"  null95 {r[name]['null95']:.2f}" if null else ""), flush=True)
    out["pairs"][f"poseidon-B vs {b}"] = r
    Path("results/baseline_decomposition.json").write_text(json.dumps(out, indent=1))
