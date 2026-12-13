"""Is cross-model convergence just the energy spectrum? Writes results/spectrum_control.json.

(1) CKA of every layer with the log radial energy spectrum of the input, for both stimulus sets.
(2) Poseidon-B vs DPOT-S best-match similarity with pixel and spectrum RDMs partialled out.
(3) Convergence within each viscosity level (removes the viscosity effect itself).
"""
import json
from pathlib import Path

import numpy as np

from platonic_pde.metrics import linear_cka, partial_rsa, rdm, rsa


def radial_spectrum(u, v, nbins=32):
    n = u.shape[-1]
    ek = (np.abs(np.fft.fft2(u)) ** 2 + np.abs(np.fft.fft2(v)) ** 2) / n**4
    k = np.fft.fftfreq(n, 1 / n)
    kr = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2).astype(int)
    return np.stack([np.bincount(kr.ravel(), weights=e.ravel(), minlength=nbins)[1:nbins] for e in ek])


def layers(d):
    return [k[:-6] for k in d.files if k.endswith("__mean") and not k.startswith(("emb", "tagg"))]


def best(A, B, fn, idx=slice(None)):
    return float(np.mean([max(fn(A[x + "__mean"][idx], B[y + "__mean"][idx]) for y in layers(B)) for x in layers(A)]))


out = {"spectrum_cka": {}}
sets = {"v1_t0.25": ("data/stimuli_pilot.npz", "data/features"), "v2_t4.0": ("data/stimuli_v2_hist.npz", "data/features_v2")}
for tag, (stim, fd) in sets.items():
    S = np.load(stim)
    spec = np.log(radial_spectrum(S["u_in"], S["v_in"]) + 1e-14)
    out["spectrum_cka"][tag] = {"spectrum_variance": float(spec.var(0).sum())}
    for f in sorted(Path(fd).glob("*.npz")):
        d = np.load(f)
        out["spectrum_cka"][tag][f.stem] = [linear_cka(d[l + "__mean"], spec) for l in layers(d)]

S = np.load("data/stimuli_v2_hist.npz")
N = len(S["nu"])
spec = np.log(radial_spectrum(S["u_in"], S["v_in"]) + 1e-14)
D_pix = rdm(np.concatenate([S["u_in"].reshape(N, -1), S["v_in"].reshape(N, -1)], 1))
D_spec = rdm(spec, "euclidean")
F = {m: np.load(f"data/features_v2/{m}.npz") for m in ["poseidon-B", "dpot-S", "poseidon-B-shuf0", "dpot-S-shuf0",
                                                     "poseidon-T", "poseidon-T-shuf0"]}
tests = {"rsa": lambda X, Y: rsa(rdm(X), rdm(Y)),
         "partial_pixels": lambda X, Y: partial_rsa(rdm(X), rdm(Y), [D_pix]),
         "partial_pixels_spectrum": lambda X, Y: partial_rsa(rdm(X), rdm(Y), [D_pix, D_spec])}
out["poseidonB_vs_dpotS"] = {k: {"trained": best(F["poseidon-B"], F["dpot-S"], fn),
                                 "shuffled": best(F["poseidon-B-shuf0"], F["dpot-S-shuf0"], fn)} for k, fn in tests.items()}
out["within_viscosity_cka"] = {}
for nu in sorted(set(S["nu"])):
    idx = np.where(S["nu"] == nu)[0]
    out["within_viscosity_cka"][f"{nu:.1e}"] = {
        "trained": best(F["poseidon-B"], F["dpot-S"], linear_cka, idx),
        "shuffled": best(F["poseidon-B-shuf0"], F["dpot-S-shuf0"], linear_cka, idx)}
out["poseidonT_vs_B_v2_exploratory"] = {"trained": best(F["poseidon-T"], F["poseidon-B"], linear_cka),
                                        "shuffled": best(F["poseidon-T-shuf0"], F["poseidon-B-shuf0"], linear_cka)}
Path("results/spectrum_control.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "spectrum_cka"}, indent=1))
