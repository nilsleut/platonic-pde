"""Extract Poseidon and DPOT activations on the v2 stimuli (shared input state t=4.0, target t=4.4)."""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.environ.get("DPOT_PATH", str(Path(__file__).resolve().parents[2] / "ext" / "DPOT")))
from platonic_pde.extract import load_dpot, load_poseidon, run_dpot, run_poseidon

ap = argparse.ArgumentParser()
ap.add_argument("--stimuli", default="data/stimuli_v2_hist.npz")
ap.add_argument("--out", default="data/features_v2")
ap.add_argument("--models", nargs="+", default=["poseidon-T", "poseidon-B", "poseidon-L", "poseidon-T-shuf0",
                                                 "poseidon-B-shuf0", "dpot-Ti", "dpot-S", "dpot-M", "dpot-S-shuf0",
                                                 "dpot-Ti-shuf0", "dpot-M-shuf0"])
args = ap.parse_args()
torch.set_num_threads(2)
S = np.load(args.stimuli)
Path(args.out).mkdir(parents=True, exist_ok=True)
for name in args.models:
    if (Path(args.out) / f"{name}.npz").exists():
        print("skip", name); continue
    fam, size, *rest = name.split("-")
    shuffle = bool(rest) and rest[0].startswith("shuf")
    seed = int(rest[0][4:]) if shuffle else 0
    t0 = time.time()
    if fam == "poseidon":
        a = float(S["poseidon_scale"]) if "poseidon_scale" in S.files else 1.0
        model = load_poseidon(size, pretrained=True, seed=seed, shuffle=shuffle)
        feats, pu, pv = run_poseidon(model, S["u_in"] * a, S["v_in"] * a, float(S["lead"]), batch=8)
        pu, pv = pu / a, pv / a
    else:
        spacing = float(S["dpot_spacing"]) if "dpot_spacing" in S.files else 0.4
        model = load_dpot(size, pretrained=True, seed=seed, shuffle=shuffle)
        feats, pu, pv = run_dpot(model, S["u_hist"], S["v_hist"], spacing=spacing)
    flat = {f"{layer}__{pool}": arr for layer, d in feats.items() for pool, arr in d.items()}
    np.savez_compressed(Path(args.out) / f"{name}.npz", pred_u=pu, pred_v=pv, **flat)
    tu, tv = S["u_tgt"], S["v_tgt"]
    err = np.sqrt(((pu - tu) ** 2 + (pv - tv) ** 2).mean() / (tu**2 + tv**2).mean())
    pers = np.sqrt(((S["u_in"] - tu) ** 2 + (S["v_in"] - tv) ** 2).mean() / (tu**2 + tv**2).mean())
    print(f"{name}: {time.time() - t0:.0f}s  rel. error {err:.3f}  (persistence {pers:.3f})", flush=True)
    del model
