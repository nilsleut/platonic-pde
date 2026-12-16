"""MPP-AViT adapter (Multiple Physics Pretraining, McCabe et al., PolymathicAI/multiple_physics_pretraining).

Test 3 of pre-registration 2. Needs the MPP repository (MPP_PATH, its models/ directory is put on the
path) and the released weights (MPP_WEIGHTS, the folder with MPP_AViT_Ti/S/B/L from the authors' Google
Drive link in the MPP README).

How the model is used (from models/avit.py and train_basic.py of the repository):
- input (T, B, C, H, W): T past frames at the dataset's native frame spacing, C state variables selected
  by `state_labels` from a 12-entry vocabulary (use_all_fields order: swe h = 0; incompNS Vx, Vy,
  particles = 1, 2, 3; diffre2d = 4, 5; compNS Vx, Vy, density, pressure = 6, 7, 8, 9),
  `bcs` (B, 2) with 1 = periodic per axis;
- each sample and channel is normalised by its own mean and std over time and space, so the overall
  velocity amplitude is removed. This is the Navier-Stokes similarity part of the adapter: a flow
  with velocities scaled by a is shown identically; what remains free is how much the flow moves per
  frame (here fixed by the stimuli: frame spacing 1.0, target one frame ahead) and its size in pixels;
- output: the full state one frame after the last input frame (the training target is the next frame).

Variants (all reported; at most 8 by pre-registration 2), fixed before the first evaluation:
  V1 incompNS labels (Vx, Vy), periodic bcs, 10 frames, 128 px
  V2 incompNS labels, non-periodic bcs (as in training on PDEBench incompNS), 10 frames, 128 px
  V3 compNS labels (Vx, Vy, density = 1, pressure = 0), periodic, 10 frames, 128 px
  V4 compNS labels, velocities only (Vx, Vy), periodic, 10 frames, 128 px
  V5 incompNS labels, periodic, last 4 frames, 128 px
  V6 compNS 4 fields, periodic, last 4 frames, 128 px
  V7 incompNS labels, periodic, 10 frames, Fourier-interpolated to 256 px (prediction truncated back)
  V8 compNS 4 fields, periodic, 10 frames, 256 px
Features: output of the embedding ("emb", excluded from the analysis as for the other models) and of
each processor block ("blk0".."blk11"), at the last input frame, as tokens on the (H/16, W/16) grid,
pooled "mean" and "grid4".
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

from platonic_pde.extract import pool_tokens

MPP_SIZES = {"Ti": (192, 3, 12), "S": (384, 6, 12), "B": (768, 12, 12), "L": (1024, 16, 24)}  # embed, heads, blocks
VARIANTS = {
    "V1": dict(labels=(1, 2), extra=(), bcs=(1, 1), frames=10, px=128),
    "V2": dict(labels=(1, 2), extra=(), bcs=(0, 0), frames=10, px=128),
    "V3": dict(labels=(6, 7, 8, 9), extra=(1.0, 0.0), bcs=(1, 1), frames=10, px=128),
    "V4": dict(labels=(6, 7), extra=(), bcs=(1, 1), frames=10, px=128),
    "V5": dict(labels=(1, 2), extra=(), bcs=(1, 1), frames=4, px=128),
    "V6": dict(labels=(6, 7, 8, 9), extra=(1.0, 0.0), bcs=(1, 1), frames=4, px=128),
    "V7": dict(labels=(1, 2), extra=(), bcs=(1, 1), frames=10, px=256),
    "V8": dict(labels=(6, 7, 8, 9), extra=(1.0, 0.0), bcs=(1, 1), frames=10, px=256),
}


def _import_avit():
    path = os.path.join(os.environ.get("MPP_PATH", ""), "models")
    if path not in sys.path:
        sys.path.insert(0, path)
    import avit  # noqa: E402  (MPP repository)
    return avit


def load_mpp(size="B", seed=0, shuffle=False):
    """Released weights; shuffle=True permutes the trained weights within each tensor (as for the other models)."""
    avit = _import_avit()
    e, h, nb = MPP_SIZES[size]
    params = SimpleNamespace(patch_size=[16, 16], embed_dim=e, processor_blocks=nb, n_states=12, block_type="axial",
                             time_type="attention", space_type="axial_attention", num_heads=h, bias_type="rel",
                             gradient_checkpointing=False)
    model = avit.build_avit(params)
    sd = torch.load(os.path.join(os.environ["MPP_WEIGHTS"], f"MPP_AViT_{size}"), map_location="cpu", weights_only=False)
    sd = sd.get("model_state", sd)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    model.load_state_dict(sd)
    if shuffle:
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in model.parameters():
                flat = p.view(-1)
                flat.copy_(flat[torch.randperm(flat.numel(), generator=g)])
    return model.eval()


def _resample(a, n):
    """Periodic Fourier resampling of the last two axes to n x n (exact for band-limited fields)."""
    m = a.shape[-1]
    if m == n:
        return a
    A = np.fft.fftshift(np.fft.fft2(a), axes=(-2, -1))
    if n > m:
        p = (n - m) // 2
        A = np.pad(A, [(0, 0)] * (a.ndim - 2) + [(p, p), (p, p)])
    else:
        c = (m - n) // 2
        A = A[..., c:c + n, c:c + n]
    return np.real(np.fft.ifft2(np.fft.ifftshift(A, axes=(-2, -1)))) * (n / m) ** 2


@torch.no_grad()
def run_mpp(model, u_hist, v_hist, variant="V1", batch=8, poolings=("mean", "grid4")):
    """u_hist, v_hist: (N, T, n, n). Returns ({layer: {pooling: (N, F)}}, predicted u, predicted v) one frame ahead."""
    cfg = VARIANTS[variant]
    n0 = u_hist.shape[-1]
    names = {"emb": model.embed, **{f"blk{i}": b for i, b in enumerate(model.blocks)}}
    store, hooks = {}, []
    for k, mod in names.items():
        def hook(_m, _i, out, k=k):
            t = out.detach().float()
            if k == "emb":                       # ((T B), C, h, w)
                t = t.reshape(store["_T"], -1, *t.shape[1:])
            t = t[-1].flatten(2).transpose(1, 2)  # last frame -> (B, L, C)
            store[k] = {p: pool_tokens(t, p) for p in poolings}
        hooks.append(mod.register_forward_hook(hook))
    feats = {k: {p: [] for p in poolings} for k in names}
    pu, pv = [], []
    for s in range(0, len(u_hist), batch):
        uh = _resample(u_hist[s:s + batch, -cfg["frames"]:].astype(np.float64), cfg["px"])
        vh = _resample(v_hist[s:s + batch, -cfg["frames"]:].astype(np.float64), cfg["px"])
        chans = [uh, vh] + [np.full_like(uh, c) for c in cfg["extra"]]
        x = torch.from_numpy(np.stack(chans, 2).astype(np.float32)).permute(1, 0, 2, 3, 4)  # T, B, C, H, W
        B = x.shape[1]
        store["_T"] = x.shape[0]
        labels = torch.tensor([list(cfg["labels"])] * B)
        bcs = torch.tensor([list(cfg["bcs"])] * B)
        y = model(x, labels, bcs).numpy().astype(np.float64)          # B, C, H, W
        pu.append(_resample(y[:, 0], n0).astype(np.float32))
        pv.append(_resample(y[:, 1], n0).astype(np.float32))
        for k in names:
            for p in poolings:
                feats[k][p].append(store[k][p])
    for h in hooks:
        h.remove()
    feats = {k: {p: torch.cat(feats[k][p]).numpy() for p in poolings} for k in feats}
    return feats, np.concatenate(pu), np.concatenate(pv)
