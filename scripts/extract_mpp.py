"""MPP-AViT activations and predictions (Test 3, pre-registration 2), same output format as extract_v2.py.

Needs MPP_PATH (clone of PolymathicAI/multiple_physics_pretraining) and MPP_WEIGHTS (folder with the
released MPP_AViT_* files). See platonic_pde/extract_mpp.py for the adapter and its variants.

  python scripts/extract_mpp.py --stimuli data/seed0/stimuli_forced.npz --variant V1 --plausibility
      prints the relative error against persistence only (no files)
  python scripts/extract_mpp.py --stimuli ... --out data/seed3/features_forced --variant V1 --models mpp-B mpp-B-shuf0
      writes <out>/<model>.npz with pred_u, pred_v and <layer>__<pooling> as extract_v2.py does
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from platonic_pde.extract_mpp import load_mpp, run_mpp

ap = argparse.ArgumentParser()
ap.add_argument("--stimuli", required=True)
ap.add_argument("--out", default=None)
ap.add_argument("--variant", default="V1")
ap.add_argument("--models", nargs="+", default=["mpp-B", "mpp-B-shuf0"])
ap.add_argument("--plausibility", action="store_true")
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()
torch.set_num_threads(args.threads)
S = np.load(args.stimuli)
tu, tv = S["u_tgt"], S["v_tgt"]
den = (tu**2 + tv**2).mean()
pers = np.sqrt(((S["u_in"] - tu) ** 2 + (S["v_in"] - tv) ** 2).mean() / den)
models = ["mpp-B"] if args.plausibility else args.models
for name in models:
    if args.out and (Path(args.out) / f"{name}.npz").exists():
        print("skip", name); continue
    _, size, *rest = name.split("-")
    shuffle = bool(rest) and rest[0].startswith("shuf")
    t0 = time.time()
    model = load_mpp(size, seed=int(rest[0][4:]) if shuffle else 0, shuffle=shuffle)
    feats, pu, pv = run_mpp(model, S["u_hist"], S["v_hist"], variant=args.variant)
    err = np.sqrt(((pu - tu) ** 2 + (pv - tv) ** 2).mean() / den)
    print(f"{name} {args.variant}: {time.time() - t0:.0f}s  rel. error {err:.3f}  (persistence {pers:.3f})  "
          f"{'PASS' if err < pers else 'fail'}", flush=True)
    if not args.plausibility:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        flat = {f"{layer}__{pool}": arr for layer, d in feats.items() for pool, arr in d.items()}
        np.savez_compressed(Path(args.out) / f"{name}.npz", pred_u=pu, pred_v=pv, variant=args.variant, **flat)
