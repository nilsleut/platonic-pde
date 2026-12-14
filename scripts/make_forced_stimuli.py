"""Forced turbulence: a second physical regime, close to DPOT's FNO pretraining data.

Vorticity forcing f = 0.1 (sin 2pi(x+y) + cos 2pi(x+y)), viscosities 1e-4 and 1e-5, initial
conditions from both families at low amplitude. Snapshots every 1.0 time unit (DPOT's native
frame spacing): history t = 3..12, input state t = 12, target t = 13. Between flows the energy
spectrum varies much less than in the decaying sets, so convergence that is not explained by the
spectrum or the coarse field has more room to show.

Adapters stored with the stimuli (chosen by a plausibility test, see README):
- DPOT: frame spacing 1.0, no rescaling.
- Poseidon: velocities scaled by a = 0.39 / rms(u) (Poseidon's normalisation scale), lead time
  1/a, predictions scaled back by 1/a. By Navier-Stokes similarity this is the same flow.
"""
import argparse
from pathlib import Path

import numpy as np

from platonic_pde.ns2d import IC_FAMILIES, Grid, fno_forcing, simulate

ap = argparse.ArgumentParser()
ap.add_argument("--n-per-cell", type=int, default=48)
ap.add_argument("--out", default="data/stimuli_forced.npz")
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--rotated", action="store_true", help="forcing turned by 90 degrees (control for DPOT's training data)")
ap.add_argument("--kvec", default=None, help="forcing wavevector 'a,b' instead of (1,1), e.g. 2,1")
ap.add_argument("--amp", type=float, default=0.1, help="initial velocity rms (v2 uses 0.4)")
ap.add_argument("--spacing", type=float, default=1.0,
                help="frame spacing of the history and lead time (multiple of 0.1, at most 1.0); "
                     "DPOT then sees frames spaced and scaled by this value, as in the v2 adapter (0.4)")
ap.add_argument("--no-forcing", action="store_true",
                help="matched decaying control: same viscosities, initial conditions, times and adapters, no forcing")
args = ap.parse_args()

VISCOSITIES = [1e-4, 1e-5]
STEP = int(round(args.spacing / 0.1))
assert 1 <= STEP <= 10 and abs(STEP * 0.1 - args.spacing) < 1e-9, "--spacing must be a multiple of 0.1 in [0.1, 1.0]"
KEEP = list(range(120 - 9 * STEP, 121, STEP)) + [120 + STEP]  # 10 history frames ending at t = 12, target t = 12 + spacing
g = Grid(128)
f = None if args.no_forcing else fno_forcing(g, rotated=args.rotated, kvec=tuple(int(x) for x in args.kvec.split(",")) if args.kvec else None)
rng = np.random.default_rng(args.seed)
rows = {k: [] for k in ["u_hist", "v_hist", "u_in", "v_in", "u_tgt", "v_tgt", "family", "nu", "energy", "enstrophy"]}
for fam in IC_FAMILIES:
    for nu in VISCOSITIES:
        w0 = IC_FAMILIES[fam](args.n_per_cell, g, rng, target_rms=args.amp)
        o = simulate(w0, nu, g, t_final=13.0, n_snap=131, dt=1e-2 * min(1.0, 0.1 / args.amp), keep=KEEP, forcing=f)
        rows["u_hist"].append(o["u"][:, :10]); rows["v_hist"].append(o["v"][:, :10])
        rows["u_in"].append(o["u"][:, 9]); rows["v_in"].append(o["v"][:, 9])
        rows["u_tgt"].append(o["u"][:, 10]); rows["v_tgt"].append(o["v"][:, 10])
        rows["energy"].append(o["energy"][:, 9]); rows["enstrophy"].append(o["enstrophy"][:, 9])
        rows["family"] += [fam] * args.n_per_cell
        rows["nu"] += [nu] * args.n_per_cell
        print(fam, nu, "done", flush=True)

out = {k: (np.concatenate(v) if isinstance(v[0], np.ndarray) else np.array(v)) for k, v in rows.items()}
rms = float(np.sqrt((out["u_in"] ** 2 + out["v_in"] ** 2).mean() / 2))
scale = 0.39 / rms
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.out, t_in=12.0, lead=args.spacing / scale, dpot_spacing=args.spacing, poseidon_scale=scale, **out)
print("saved", args.out, "poseidon scale", round(scale, 3), {k: v.shape for k, v in out.items()})
