"""Spectrum-matched stimuli: the direct test of "spectrum, not flow".

24 groups (2 families x 4 viscosities x 3) of 8 siblings. All siblings of a group start from
the same 2D vorticity power spectrum |w_hat(k)| with independent random phases, so they differ
only in structure. They are evolved exactly like stimuli v2 (input t = 4.0 with a 10-frame
history spaced 0.4, target t = 4.4). Nonlinear transfer lets their spectra drift slightly apart;
that residual is measured and reported.
"""
import argparse
from pathlib import Path

import numpy as np

from platonic_pde.ns2d import IC_FAMILIES, Grid, _irfft, _rfft, simulate

ap = argparse.ArgumentParser()
ap.add_argument("--groups-per-cell", type=int, default=3)
ap.add_argument("--siblings", type=int, default=8)
ap.add_argument("--out", default="data/stimuli_spec.npz")
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()

VISCOSITIES = [1e-4, 4e-4, 1.6e-3, 6.4e-3]
g = Grid(128)
rng = np.random.default_rng(args.seed)
rows = {k: [] for k in ["u_hist", "v_hist", "u_in", "v_in", "u_tgt", "v_tgt", "family", "nu", "group",
                        "energy", "enstrophy"]}
gid = 0
for fam in IC_FAMILIES:
    for nu in VISCOSITIES:
        w0 = []
        groups = []
        for _ in range(args.groups_per_cell):
            base = IC_FAMILIES[fam](1, g, rng)[0]
            amp = np.abs(_rfft(base))
            for _ in range(args.siblings):
                phase = np.angle(_rfft(rng.normal(size=(g.n, g.n))))  # Hermitian-consistent random phases
                w0.append(_irfft(amp * np.exp(1j * phase), g.n))
                groups.append(gid)
            gid += 1
        w0 = np.stack(w0)
        o = simulate(w0, nu, g, t_final=4.4, n_snap=12, dt=4e-3, keep=list(range(1, 12)))
        rows["u_hist"].append(o["u"][:, :10]); rows["v_hist"].append(o["v"][:, :10])
        rows["u_in"].append(o["u"][:, 9]); rows["v_in"].append(o["v"][:, 9])
        rows["u_tgt"].append(o["u"][:, 10]); rows["v_tgt"].append(o["v"][:, 10])
        rows["energy"].append(o["energy"][:, 9]); rows["enstrophy"].append(o["enstrophy"][:, 9])
        rows["family"] += [fam] * len(groups); rows["nu"] += [nu] * len(groups); rows["group"] += groups
        print(fam, nu, "done", flush=True)

out = {k: (np.concatenate(v) if isinstance(v[0], np.ndarray) else np.array(v)) for k, v in rows.items()}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.out, t_in=4.0, lead=0.4, **out)
print("saved", args.out, {k: v.shape for k, v in out.items()})
