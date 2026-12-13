"""Generic, fast decomposition of cross-model agreement into classical reduced descriptions.

For any stimulus set and feature directory: best-match linear CKA between two models
(trained and weight-shuffled), (1) raw, (2) after removing the energy spectrum, (3) after removing
the spectrum and the coarse-grained 4x4 field; with a permutation null for (2) and (3).

Removal is by linear regression on the top principal components of each description (10 for the
log radial spectrum, 60 for the coarse field u, v, vorticity); if the stimuli carry spectrum-matched
groups, the spectrum is removed by group-centring instead, which is exact. Features are first reduced
to N x N Gram factors (CKA, centring and regression residuals are unchanged), which makes this fast.

Usage: python scripts/decompose.py STIMULI FEATURE_DIR OUT_JSON [n_perm]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

from platonic_pde.metrics import linear_cka
from platonic_pde.ns2d import Grid, vorticity_from_velocity

stim, feat_dir, out_path = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
n_perm = int(sys.argv[4]) if len(sys.argv) > 4 else 100
S = np.load(stim)
N = len(S["nu"])
groups = S["group"] if "group" in S.files else None
rng = np.random.default_rng(0)


def gram_factor(X):
    X = X.astype(np.float64)
    if X.shape[1] <= X.shape[0]:
        return X
    K = X @ X.T
    w, Q = np.linalg.eigh(K)
    return Q * np.sqrt(np.clip(w, 0, None))


def radial_spectrum(u, v, nbins=32):
    n = u.shape[-1]
    ek = (np.abs(np.fft.fft2(u)) ** 2 + np.abs(np.fft.fft2(v)) ** 2) / n**4
    k = np.fft.fftfreq(n, 1 / n)
    kr = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2).astype(int)
    return np.stack([np.bincount(kr.ravel(), weights=e.ravel(), minlength=nbins)[1:nbins] for e in ek])


def pcs(Z, k):
    Z = Z - Z.mean(0)
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    return U[:, :k] * s[:k]


def center_groups(X):
    X = X.copy()
    for g in np.unique(groups):
        X[groups == g] -= X[groups == g].mean(0)
    return X


def resid(X, Z):
    Z1 = np.column_stack([Z, np.ones(len(Z))])
    beta, *_ = np.linalg.lstsq(Z1, X, rcond=None)
    return X - Z1 @ beta


g = Grid(S["u_in"].shape[-1])
w_in = vorticity_from_velocity(S["u_in"].astype(float), S["v_in"].astype(float), g)
spec = np.log(radial_spectrum(S["u_in"], S["v_in"]) + 1e-14)
coarse = np.concatenate([Fn.adaptive_avg_pool2d(torch.from_numpy(np.asarray(a, np.float32))[:, None], 4)
                         .reshape(N, -1).numpy() for a in (S["u_in"], S["v_in"], w_in)], 1).astype(np.float64)
# anisotropic 2D power spectrum for |kx|, |ky| <= 8 (the radial spectrum cannot see directions)
n = S["u_in"].shape[-1]
kk = np.fft.fftfreq(n, 1 / n)
sel = np.abs(kk) <= 8
ek = (np.abs(np.fft.fft2(S["u_in"].astype(float))) ** 2 + np.abs(np.fft.fft2(S["v_in"].astype(float))) ** 2) / n**4
spec2d = np.log(ek[:, sel][:, :, sel].reshape(N, -1) + 1e-14)
Zs = pcs(spec, 10)
if groups is not None:
    remove_spec = center_groups
    Zc = pcs(center_groups(coarse), 60)
    Z2 = pcs(resid(center_groups(spec2d), Zc), 40)
else:
    remove_spec = lambda X: resid(X, Zs)  # noqa: E731
    Zc = pcs(resid(coarse, Zs), 60)
    Z2 = pcs(resid(resid(spec2d, Zs), Zc), 40)
PREP = {"raw": lambda X: X, "minus_spectrum": remove_spec,
        "minus_spectrum_and_coarse": lambda X: resid(remove_spec(X), Zc),
        "minus_spectrum_coarse_2dspec": lambda X: resid(resid(remove_spec(X), Zc), Z2)}


def perm():
    if groups is None:
        return rng.permutation(N)
    p = np.arange(N)
    for gg in np.unique(groups):
        i = np.where(groups == gg)[0]
        p[i] = rng.permutation(i)
    return p


def load(name):
    d = np.load(feat_dir / f"{name}.npz")
    layers = sorted({k.rsplit("__", 1)[0] for k in d.files if "__" in k} - {"emb", "tagg"})
    return {f"{L}__{p}": gram_factor(d[f"{L}__{p}"]) for L in layers for p in ("mean", "grid4") if f"{L}__{p}" in d.files}, d


def best(A, B, pool, prep, p=None):
    Ak = [prep(v) for k, v in A.items() if k.endswith(pool)]
    Bk = [prep(v) for k, v in B.items() if k.endswith(pool)]
    if p is not None:
        Bk = [b[p] for b in Bk]
    return float(np.mean([max(linear_cka(a, b) for b in Bk) for a in Ak]))


available = {f.stem for f in feat_dir.glob("*.npz")}
pairs = [(a, b) for a, b in [("poseidon-B", "dpot-S"), ("poseidon-B", "dpot-Ti"), ("poseidon-B", "dpot-M"),
                             ("dpot-Ti", "dpot-S"), ("poseidon-B", "walrus"), ("poseidon-B", "gphyt"),
                             ("dpot-S", "walrus"), ("dpot-S", "gphyt")]
         if a in available and b in available]
F = {}
out = {"stimuli": stim, "n": int(N), "grouped": groups is not None, "pairs": {}, "describe_by": {}}
tu, tv = S["u_tgt"], S["v_tgt"]
den = (tu**2 + tv**2).mean()
out["persistence_error"] = float(np.sqrt(((S["u_in"] - tu) ** 2 + (S["v_in"] - tv) ** 2).mean() / den))
out["errors"] = {}
for m in sorted(available):
    F[m], raw = load(m)
    out["errors"][m] = float(np.sqrt(((raw["pred_u"].astype(np.float64) - tu) ** 2 + (raw["pred_v"].astype(np.float64) - tv) ** 2).mean() / den))
    out["describe_by"][m] = {
        "spectrum_cka_mean": max(linear_cka(v, spec) for k, v in F[m].items() if k.endswith("mean")),
        "coarse_cka_grid4": max(linear_cka(remove_spec(v), remove_spec(coarse)) for k, v in F[m].items() if k.endswith("grid4")),
    }
print("persistence", round(out["persistence_error"], 3), "errors", {k: round(v, 3) for k, v in out["errors"].items()}, flush=True)
for a, b in pairs:
    sa, sb = f"{a}-shuf0", f"{b}-shuf0"
    r = {}
    for pool in ("mean", "grid4"):
        for name, prep in PREP.items():
            t = best(F[a], F[b], pool, prep)
            c = best(F[sa], F[sb], pool, prep) if sa in F and sb in F else None
            null = [best(F[a], F[b], pool, prep, perm()) for _ in range(n_perm)] if name != "raw" else []
            r[f"{pool}/{name}"] = {"trained": t, "shuffled": c, "null95": float(np.quantile(null, 0.95)) if null else None}
            print(f"{a:11s} vs {b:8s} {pool:5s} {name:26s} trained {t:.2f}  shuffled {c if c is None else round(c, 2)}"
                  + (f"  null95 {r[f'{pool}/{name}']['null95']:.2f}" if null else ""), flush=True)
    out["pairs"][f"{a} vs {b}"] = r
Path(out_path).parent.mkdir(parents=True, exist_ok=True)
Path(out_path).write_text(json.dumps(out, indent=1))
