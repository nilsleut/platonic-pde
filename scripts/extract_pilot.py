"""Extract layer activations and predictions for all pilot models on the stimulus set."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from platonic_pde.extract import POSEIDON_LAYERS, load_poseidon, run_poseidon

ap = argparse.ArgumentParser()
ap.add_argument("--stimuli", default="data/stimuli_pilot.npz")
ap.add_argument("--out", default="data/features")
ap.add_argument("--models", nargs="+", default=["T", "B", "T-rand0", "T-rand1", "T-rand2", "B-rand0"])
args = ap.parse_args()

torch.set_num_threads(2)
S = np.load(args.stimuli)
Path(args.out).mkdir(parents=True, exist_ok=True)
for name in args.models:
    size, _, rest = name.partition("-")
    pretrained = rest == ""
    shuffle = rest.startswith("shuf")
    seed = int(rest.replace("rand", "").replace("shuf", "")) if not pretrained else 0
    t0 = time.time()
    model = load_poseidon(size, pretrained=pretrained, seed=seed, shuffle=shuffle)
    feats, pu, pv = run_poseidon(model, S["u_in"], S["v_in"], float(S["lead"]), batch=8)
    flat = {f"{layer}__{pool}": arr for layer, d in feats.items() for pool, arr in d.items()}
    np.savez_compressed(Path(args.out) / f"poseidon-{name}.npz", pred_u=pu, pred_v=pv, **flat)
    print(f"{name}: {time.time() - t0:.0f}s, layers={list(POSEIDON_LAYERS)}", flush=True)
    del model
