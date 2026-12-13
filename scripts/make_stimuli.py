"""Generate the pilot stimulus set: 2 initial-condition families x 4 viscosities x N seeds.

Input state = snapshot at t=0.25 (each flow has evolved under its own viscosity),
target = snapshot at t=0.5 (lead time 0.25). nu = 4e-4 matches Poseidon's NS pretraining data.
"""
import argparse
from pathlib import Path

import numpy as np

from platonic_pde.ns2d import IC_FAMILIES, Grid, simulate

ap = argparse.ArgumentParser()
ap.add_argument("--n-per-cell", type=int, default=24)
ap.add_argument("--out", default="data/stimuli_pilot.npz")
ap.add_argument("--seed", type=int, default=2026)
args = ap.parse_args()

VISCOSITIES = [1e-4, 4e-4, 1.6e-3, 6.4e-3]
g = Grid(128)
rng = np.random.default_rng(args.seed)
rows = {k: [] for k in ["u_in", "v_in", "u_tgt", "v_tgt", "family", "nu", "energy", "enstrophy"]}
for fam in IC_FAMILIES:
    for nu in VISCOSITIES:
        w0 = IC_FAMILIES[fam](args.n_per_cell, g, rng)
        o = simulate(w0, nu, g, dt=2e-3, keep=[5, 10])
        rows["u_in"].append(o["u"][:, 0]); rows["v_in"].append(o["v"][:, 0])
        rows["u_tgt"].append(o["u"][:, 1]); rows["v_tgt"].append(o["v"][:, 1])
        rows["family"] += [fam] * args.n_per_cell
        rows["nu"] += [nu] * args.n_per_cell
        rows["energy"].append(o["energy"][:, 0]); rows["enstrophy"].append(o["enstrophy"][:, 0])
        print(fam, nu, "done", flush=True)

out = {k: (np.concatenate(v) if isinstance(v[0], np.ndarray) else np.array(v)) for k, v in rows.items()}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.out, t_in=0.25, lead=0.25, **out)
print("saved", args.out, {k: v.shape for k, v in out.items()})
