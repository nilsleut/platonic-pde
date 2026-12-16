"""Generic, fast decomposition of cross-model agreement into classical reduced descriptions.

For any stimulus set and feature directory: best-match linear CKA between two models
(trained and weight-shuffled), (1) raw, (2) after removing the energy spectrum, (3) after removing
the spectrum and the coarse-grained 4x4 field, (4) after also removing the anisotropic 2D spectrum,
optionally (5) all three removed nonlinearly (--kernel); with a permutation null for (2)-(5).

Removal is by linear regression on the top principal components of each description (default 10
for the log radial spectrum, 40 for the coarse field u, v, vorticity, 20 for the 2D spectrum); if the stimuli carry spectrum-matched
groups, the spectrum is removed by group-centring instead, which is exact. Features are first reduced
to N x N Gram factors (CKA, centring and regression residuals are unchanged), which makes this fast.

Usage: python scripts/decompose.py STIMULI FEATURE_DIR OUT_JSON [n_perm]
       [--pcs 10,40,20] [--kernel] [--subset low|high]

--pcs     principal components used for spectrum, coarse field and 2D spectrum (sensitivity).
          Default 10,40,20 (70 regressors for N = 192). Until 13 Dec 2026 the default was 10,60,40
          (nominally 110 regressors, effectively 98 because the coarse field has only 48 columns;
          more than N/2); the total is now capped at N/2.
--kernel  adds "minus_all_kernel": all three descriptions removed by RBF kernel ridge regression
          (nonlinear), ridge strength chosen per feature matrix by exact leave-one-out error.
--subset  keep only the stimuli with below-median (low) or above-median (high) mean prediction
          error of Poseidon-B and DPOT-S (tests whether convergence just tracks accuracy;
          not for spectrum-matched groups).
Leak test for the cross-validated kernel row (Block T, all need --cv; without them the output is unchanged):
--surrogate           replace every feature matrix by a surrogate that shares nothing beyond the descriptions:
                      in-sample RBF kernel-ridge fit of the features from the descriptions (lambda by LOO),
                      plus independent Gaussian noise (own seed per model) whose variance per column equals
                      the column's residual variance after minus_all_cv_kernel. Any agreement above the null
                      left after minus_all_cv_kernel is then an artefact of the method.
--rownorm             adds the diagnostic row minus_all_cv_kernel_rownorm (each residual row scaled to norm 1)
                      and "leverage": Spearman correlations of per-stimulus residual norms (Poseidon-B, DPOT-S,
                      4x4) with each other and with outlyingness in description space (mean distance to the
                      5 nearest neighbours in the standardised description PCs).
--kernel-width-mult   RBF bandwidth multiplier for the cross-validated kernel (default 1; 0.5 and 2 for T3).
Surrogate test for the linear rows (Block U):
--surrogate-row ROW   row whose residual variance sets the surrogate noise (default minus_all_cv_kernel, as in
                      Block T); Block U uses minus_spectrum_coarse_2dspec and minus_all_cv_linear.
--rows ROW[,ROW]      compute only these rows (default: all). Only skips work; the values of the rows computed
                      (trained, shuffled and null95) are unchanged. With --surrogate-row only the matching row is meaningful.
Pre-registered confirmation (PREREG.md):
--surrogate-draws N   with --surrogate: instead of one surrogate (noise seed crc32(model)), N independent noise
                      draws with seeds SEED0 .. SEED0+N-1 (each model its own stream, seed [SEED0+i, crc32(model)]).
                      The fit and the noise variance are the same in every draw. Writes only "surrogate_draws":
                      per pair and pool/row the list of N surrogate CKAs (trained pairs only, no controls, no null);
                      trained, shuffled and null95 come from the ordinary run on the real features.
--surrogate-seed0 S   first noise seed of the draws (default 1000).
Fourth description block (PREREG.md, pre-registration 2, Test 2):
--sf                  adds the block «sf» (platonic_pde/descriptors.py: velocity and vorticity structure functions,
                      vorticity histogram and moments, coherent vortices, energy/enstrophy/palinstrophy; 66 features,
                      log where strictly positive, standardised, K_SF = 20 principal components, residualised on the
                      first three blocks like those are on each other) and the row minus_all4 =
                      minus_spectrum_coarse_2dspec followed by removal of the sf block. With --cv the kernel and the
                      cross-validated rows use all four blocks; for the surrogates use --surrogate-row minus_all4.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

from platonic_pde.metrics import linear_cka
from platonic_pde.ns2d import Grid, vorticity_from_velocity

ap = argparse.ArgumentParser()
ap.add_argument("stim")
ap.add_argument("feat_dir")
ap.add_argument("out_path")
ap.add_argument("n_perm", nargs="?", type=int, default=100)
ap.add_argument("--pcs", default="10,40,20")
ap.add_argument("--kernel", action="store_true")
ap.add_argument("--subset", choices=["low", "high"], default=None)
ap.add_argument("--cv", action="store_true",
                help="adds cross-validated removal rows: each stimulus's part explained by the descriptions is "
                     "predicted by a model fitted on the other folds (10-fold), linear and RBF kernel ridge. "
                     "Only what the descriptions predict out of sample is removed, so flexible regressors cannot "
                     "absorb stimulus identity")
ap.add_argument("--coarse-res", type=int, default=4,
                help="resolution of the coarse-grained field that is removed (4 = 4x4, 8 = 8x8, 16 = 16x16); "
                     "the number of its principal components stays --pcs[1]")
ap.add_argument("--surrogate", action="store_true", help="leak test: surrogate features (see docstring)")
ap.add_argument("--rownorm", action="store_true", help="diagnostic row minus_all_cv_kernel_rownorm and leverage stats")
ap.add_argument("--kernel-width-mult", type=float, default=1.0, help="RBF bandwidth multiplier for the --cv kernel")
ap.add_argument("--surrogate-row", default="minus_all_cv_kernel",
                help="row whose per-column residual variance sets the surrogate noise (needs --surrogate)")
ap.add_argument("--rows", default=None, help="comma-separated rows to compute (default: all)")
ap.add_argument("--surrogate-draws", type=int, default=0, help="number of independent surrogate noise draws (needs --surrogate)")
ap.add_argument("--surrogate-seed0", type=int, default=1000, help="first noise seed of --surrogate-draws")
ap.add_argument("--sf", action="store_true", help="fourth description block sf and row minus_all4 (see docstring)")
args = ap.parse_args()
if (args.surrogate or args.rownorm or args.kernel_width_mult != 1.0) and not args.cv:
    raise SystemExit("--surrogate, --rownorm and --kernel-width-mult need --cv")
if args.surrogate_row != "minus_all_cv_kernel" and not args.surrogate:
    raise SystemExit("--surrogate-row needs --surrogate")
if args.surrogate_draws and not args.surrogate:
    raise SystemExit("--surrogate-draws needs --surrogate")
stim, feat_dir, out_path, n_perm = args.stim, Path(args.feat_dir), args.out_path, args.n_perm
K_SPEC, K_COARSE, K_2D = (int(x) for x in args.pcs.split(","))
S = dict(np.load(stim))
idx_keep = None
if args.subset:
    if "group" in S:
        raise SystemExit("--subset is not defined for spectrum-matched groups")

    def _err(name):
        d = np.load(Path(feat_dir) / f"{name}.npz")
        tu, tv = S["u_tgt"], S["v_tgt"]
        return np.sqrt(((d["pred_u"].astype(np.float64) - tu) ** 2 + (d["pred_v"].astype(np.float64) - tv) ** 2).mean((1, 2))
                       / (tu**2 + tv**2).mean((1, 2)))

    e = 0.5 * (_err("poseidon-B") + _err("dpot-S"))
    med = np.median(e)
    idx_keep = np.where(e <= med)[0] if args.subset == "low" else np.where(e > med)[0]
    S = {k: (v[idx_keep] if hasattr(v, "shape") and v.ndim > 0 and v.shape[0] == len(e) else v) for k, v in S.items()}
N = len(S["nu"])
groups = S["group"] if "group" in S else None
K_SF = 20 if args.sf else 0
if K_SF and K_SPEC + K_COARSE + K_2D + K_SF > N / 2:
    raise SystemExit(f"--sf: {K_SPEC + K_COARSE + K_2D + K_SF} regressors for N = {N} stimuli; keep at or below N/2")
if K_SPEC + K_COARSE + K_2D > N / 2:
    raise SystemExit(f"--pcs {args.pcs}: {K_SPEC + K_COARSE + K_2D} regressors for N = {N} stimuli; "
                     f"keep the total at or below N/2 = {N // 2}, otherwise the regression removes almost "
                     "everything and CKA of the residuals is meaningless")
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
coarse = np.concatenate([Fn.adaptive_avg_pool2d(torch.from_numpy(np.asarray(a, np.float32))[:, None], args.coarse_res)
                         .reshape(N, -1).numpy() for a in (S["u_in"], S["v_in"], w_in)], 1).astype(np.float64)
# anisotropic 2D power spectrum for |kx|, |ky| <= 8 (the radial spectrum cannot see directions)
n = S["u_in"].shape[-1]
kk = np.fft.fftfreq(n, 1 / n)
sel = np.abs(kk) <= 8
ek = (np.abs(np.fft.fft2(S["u_in"].astype(float))) ** 2 + np.abs(np.fft.fft2(S["v_in"].astype(float))) ** 2) / n**4
spec2d = np.log(ek[:, sel][:, :, sel].reshape(N, -1) + 1e-14)
Zs = pcs(spec, K_SPEC)
if groups is not None:
    remove_spec = center_groups
    Zc = pcs(center_groups(coarse), K_COARSE)
    Z2 = pcs(resid(center_groups(spec2d), Zc), K_2D)
else:
    remove_spec = lambda X: resid(X, Zs)  # noqa: E731
    Zc = pcs(resid(coarse, Zs), K_COARSE)
    Z2 = pcs(resid(resid(spec2d, Zs), Zc), K_2D)
PREP = {"raw": lambda X: X, "minus_spectrum": remove_spec,
        "minus_spectrum_and_coarse": lambda X: resid(remove_spec(X), Zc),
        "minus_spectrum_coarse_2dspec": lambda X: resid(resid(remove_spec(X), Zc), Z2)}
if args.sf:
    from platonic_pde.descriptors import sf_block

    _sf = sf_block(S["u_in"], S["v_in"], g)
    _pos = (_sf > 0).all(0)
    _sf[:, _pos] = np.log(_sf[:, _pos])                       # log where strictly positive
    _sf = (_sf - _sf.mean(0)) / (_sf.std(0) + 1e-12)          # standardised
    if groups is not None:
        Zsf = pcs(resid(resid(center_groups(_sf), Zc), Z2), K_SF)
    else:
        Zsf = pcs(resid(resid(resid(_sf, Zs), Zc), Z2), K_SF)
    PREP["minus_all4"] = lambda X: resid(resid(resid(remove_spec(X), Zc), Z2), Zsf)

if args.kernel:
    # RBF kernel on all three descriptions (standardised principal components), nonlinear removal
    D = np.column_stack([pcs(spec, K_SPEC), pcs(coarse, K_COARSE), pcs(spec2d, K_2D)])
    if groups is not None:
        D = np.column_stack([center_groups(pcs(coarse, K_COARSE)), center_groups(pcs(spec2d, K_2D))])
    D = (D - D.mean(0)) / (D.std(0) + 1e-12)
    sq = ((D[:, None] - D[None]) ** 2).sum(-1)
    KER = np.exp(-sq / np.median(sq[sq > 0]))
    w_k, Q_k = np.linalg.eigh(KER)
    w_k = np.clip(w_k, 0, None)
    LAMBDAS = np.mean(np.diag(KER)) * np.logspace(-3, 1, 9)

    def kernel_resid(X):
        X = remove_spec(X) if groups is not None else X
        X = X - X.mean(0)
        best_r, best_loo = None, np.inf
        QtX = Q_k.T @ X
        for lam in LAMBDAS:
            h = w_k / (w_k + lam)
            R = X - Q_k @ (h[:, None] * QtX)          # (I - H) X
            dH = (Q_k**2) @ h                          # diag(H)
            loo = ((R / (1 - dH)[:, None]) ** 2).sum()
            if loo < best_loo:
                best_r, best_loo = R, loo
        return best_r

    PREP["minus_all_kernel"] = kernel_resid  # IN-SAMPLE: overfits (can absorb stimulus identity). Legacy only;
                                              # use --cv (minus_all_cv_kernel) for conclusions.



if args.cv:
    _Dcv = np.column_stack([pcs(spec, K_SPEC), pcs(coarse, K_COARSE), pcs(spec2d, K_2D)])
    if groups is not None:
        _Dcv = np.column_stack([pcs(center_groups(coarse), K_COARSE), pcs(center_groups(spec2d), K_2D)])
    if args.sf:  # kernel and cross-validated rows use all four blocks
        _Dcv = np.column_stack([_Dcv, pcs(center_groups(_sf) if groups is not None else _sf, K_SF)])
    _Dcv = (_Dcv - _Dcv.mean(0)) / (_Dcv.std(0) + 1e-12)
    _folds = np.array_split(np.random.default_rng(123).permutation(N), 10)
    _sq = ((_Dcv[:, None] - _Dcv[None]) ** 2).sum(-1)
    _bw2 = np.median(_sq[_sq > 0])
    if args.kernel_width_mult != 1.0:
        _bw2 = _bw2 * args.kernel_width_mult**2  # bandwidth x m  ->  squared bandwidth x m^2
    _Kfull = np.exp(-_sq / _bw2)

    def _cv_resid(X, kind):
        X = remove_spec(X) if groups is not None else X
        X = X - X.mean(0)
        R = np.empty_like(X)
        for te in _folds:
            tr = np.setdiff1d(np.arange(N), te)
            if kind == "linear":
                Z1 = np.column_stack([_Dcv[tr], np.ones(len(tr))])
                beta, *_ = np.linalg.lstsq(Z1, X[tr], rcond=None)
                R[te] = X[te] - np.column_stack([_Dcv[te], np.ones(len(te))]) @ beta
            else:
                K = _Kfull[np.ix_(tr, tr)]
                w, Q = np.linalg.eigh(K)
                w = np.clip(w, 0, None)
                QtX = Q.T @ X[tr]
                best_loo, best_h = np.inf, None
                for lam in np.mean(np.diag(K)) * np.logspace(-3, 1, 9):  # inner LOO on the training fold only
                    h = w / (w + lam)
                    Rin = X[tr] - Q @ (h[:, None] * QtX)
                    dH = (Q**2) @ h
                    loo = ((Rin / (1 - dH)[:, None]) ** 2).sum()
                    if loo < best_loo:
                        best_loo, best_h, best_lam = loo, h, lam
                alpha = Q @ ((1 / (w + best_lam))[:, None] * QtX)
                R[te] = X[te] - _Kfull[np.ix_(te, tr)] @ alpha
        return R

    PREP["minus_all_cv_linear"] = lambda X: _cv_resid(X, "linear")
    PREP["minus_all_cv_kernel"] = lambda X: _cv_resid(X, "kernel")
    if args.rownorm:
        def _rownorm(X):
            R = _cv_resid(X, "kernel")
            return R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)

        PREP["minus_all_cv_kernel_rownorm"] = _rownorm

    def _surrogate_parts(X):
        """In-sample kernel-ridge fit from the descriptions (lambda by exact LOO) plus independent noise
        with the per-column residual variance of the real features after --surrogate-row
        (default minus_all_cv_kernel)."""
        Xs = remove_spec(X) if groups is not None else X - X.mean(0)
        base = X - Xs                                        # column means (or group means: the spectrum part)
        w, Q = np.linalg.eigh(_Kfull)
        w = np.clip(w, 0, None)
        QtX = Q.T @ Xs
        best_loo, best_fit = np.inf, None
        for lam in np.mean(np.diag(_Kfull)) * np.logspace(-3, 1, 9):
            h = w / (w + lam)
            fit = Q @ (h[:, None] * QtX)
            dH = (Q**2) @ h
            loo = (((Xs - fit) / (1 - dH)[:, None]) ** 2).sum()
            if loo < best_loo:
                best_loo, best_fit = loo, fit
        sd = PREP[args.surrogate_row](X).std(0)
        return base + best_fit, sd

    def _surrogate(X, srng):
        mu, sd = _surrogate_parts(X)
        return mu + srng.normal(size=X.shape) * sd


def perm():
    if groups is None:
        return rng.permutation(N)
    p = np.arange(N)
    for gg in np.unique(groups):
        i = np.where(groups == gg)[0]
        p[i] = rng.permutation(i)
    return p


def load(name):
    d = dict(np.load(feat_dir / f"{name}.npz"))
    if idx_keep is not None:
        d = {k: v[idx_keep] for k, v in d.items() if hasattr(v, "shape") and v.ndim > 0}
    layers = sorted({k.rsplit("__", 1)[0] for k in d if "__" in k} - {"emb", "tagg"})
    return {f"{L}__{p}": gram_factor(d[f"{L}__{p}"]) for L in layers for p in ("mean", "grid4") if f"{L}__{p}" in d}, d


def best(A, B, pool, prep, p=None):
    """Permutation null: B's raw rows are permuted first and the descriptions are then removed
    from the permuted B, so the null lives in the same residual space as the trained value.
    (Until 14 Dec 2026 the rows were permuted after removal, which made the null too low.)"""
    Ak = [prep(v) for k, v in A.items() if k.endswith(pool)]
    Bk = [prep(v if p is None else v[p]) for k, v in B.items() if k.endswith(pool)]
    return float(np.mean([max(linear_cka(a, b) for b in Bk) for a in Ak]))


available = {f.stem for f in feat_dir.glob("*.npz")}
pairs = [(a, b) for a, b in [("poseidon-B", "dpot-S"), ("poseidon-B", "dpot-Ti"), ("poseidon-B", "dpot-M"),
                             ("dpot-Ti", "dpot-S"), ("poseidon-B", "walrus"), ("poseidon-B", "gphyt"),
                             ("dpot-S", "walrus"), ("dpot-S", "gphyt"),
                             ("mpp-B", "poseidon-B"), ("mpp-B", "dpot-S")]   # PREREG 2, Test 3
         if a in available and b in available]
F = {}
out = {"stimuli": stim, "n": int(N), "grouped": groups is not None, "pairs": {}, "describe_by": {},
       "options": {"pcs": args.pcs, "kernel": args.kernel, "subset": args.subset, "coarse_res": args.coarse_res, "cv": args.cv}}
for _opt in ("surrogate", "rownorm"):
    if getattr(args, _opt):
        out["options"][_opt] = True
if args.kernel_width_mult != 1.0:
    out["options"]["kernel_width_mult"] = args.kernel_width_mult
if args.surrogate_row != "minus_all_cv_kernel":
    out["options"]["surrogate_row"] = args.surrogate_row
if args.sf:
    out["options"]["sf"] = True
ROWS = list(PREP)
if args.rows:
    ROWS = args.rows.split(",")
    if not set(ROWS) <= set(PREP) or (args.surrogate and args.surrogate_row not in PREP):
        raise SystemExit(f"unknown row; available: {list(PREP)}")
    out["options"]["rows"] = args.rows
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
if args.rownorm and {"poseidon-B", "dpot-S"} <= set(F):
    from scipy.stats import spearmanr

    def _resid_norm(m):
        # per-stimulus residual norm after minus_all_cv_kernel, 4x4 pooling; each layer scaled to unit RMS, then averaged
        ns = [np.linalg.norm(R, axis=1) for R in (_cv_resid(v, "kernel") for k, v in F[m].items() if k.endswith("grid4"))]
        return np.mean([x / np.sqrt((x**2).mean()) for x in ns], 0)

    _dd = np.sqrt(((_Dcv[:, None] - _Dcv[None]) ** 2).sum(-1))
    _outly = np.sort(_dd, 1)[:, 1:6].mean(1)                 # mean distance to the 5 nearest neighbours
    _np, _nd = _resid_norm("poseidon-B"), _resid_norm("dpot-S")
    out["leverage"] = {"spearman_normP_normD": float(spearmanr(_np, _nd)[0]),
                       "spearman_normP_outlying": float(spearmanr(_np, _outly)[0]),
                       "spearman_normD_outlying": float(spearmanr(_nd, _outly)[0])}
    print("leverage", {k: round(v, 3) for k, v in out["leverage"].items()}, flush=True)
if args.surrogate_draws:
    import zlib
    out["options"]["surrogate_draws"] = args.surrogate_draws
    out["options"]["surrogate_seed0"] = args.surrogate_seed0
    _models = sorted({m for pr in pairs for m in pr})
    _parts = {m: {k: _surrogate_parts(v) for k, v in F[m].items()} for m in _models}
    out["surrogate_draws"] = {f"{a} vs {b}": {f"{pool}/{name}": [] for pool in ("mean", "grid4") for name in ROWS}
                              for a, b in pairs}
    for _d in range(args.surrogate_draws):
        _seed = args.surrogate_seed0 + _d
        Fs = {}
        for m in _models:
            _srng = np.random.default_rng([_seed, zlib.crc32(m.encode())])   # own stream per model and draw
            Fs[m] = {k: mu + _srng.normal(size=mu.shape) * sd for k, (mu, sd) in _parts[m].items()}
        for a, b in pairs:
            for pool in ("mean", "grid4"):
                for name in ROWS:
                    out["surrogate_draws"][f"{a} vs {b}"][f"{pool}/{name}"].append(best(Fs[a], Fs[b], pool, PREP[name]))
        print(f"surrogate draw {_seed} done", flush=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1))
    raise SystemExit(0)
if args.surrogate:
    import zlib
    for m in F:
        _srng = np.random.default_rng(zlib.crc32(m.encode()))   # own seed per model
        F[m] = {k: _surrogate(v, _srng) for k, v in F[m].items()}
    print("features replaced by surrogates", flush=True)
for a, b in pairs:
    sa, sb = f"{a}-shuf0", f"{b}-shuf0"
    r = {}
    for pool in ("mean", "grid4"):
        for name, prep in PREP.items():
            if name not in ROWS:
                for _ in range(n_perm if name != "raw" else 0):
                    perm()  # skipped row: still draw its permutations, so the computed rows keep their nulls
                continue
            t = best(F[a], F[b], pool, prep)
            c = best(F[sa], F[sb], pool, prep) if sa in F and sb in F else None
            null = [best(F[a], F[b], pool, prep, perm()) for _ in range(n_perm)] if name != "raw" else []
            r[f"{pool}/{name}"] = {"trained": t, "shuffled": c, "null95": float(np.quantile(null, 0.95)) if null else None}
            print(f"{a:11s} vs {b:8s} {pool:5s} {name:26s} trained {t:.2f}  shuffled {c if c is None else round(c, 2)}"
                  + (f"  null95 {r[f'{pool}/{name}']['null95']:.2f}" if null else ""), flush=True)
    out["pairs"][f"{a} vs {b}"] = r
Path(out_path).parent.mkdir(parents=True, exist_ok=True)
Path(out_path).write_text(json.dumps(out, indent=1))
