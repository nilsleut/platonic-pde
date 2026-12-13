"""Activation extraction with forward hooks.

Each model adapter turns a physical state (u, v on a 128x128 periodic grid) into the model's own
input format and names the layers to read. Every adapter choice (normalisation, channel layout,
pooling) is recorded so it can become an axis of the multiverse analysis.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F


def pool_tokens(h, how):
    """h: (B, L, C) token sequence on a square grid -> (B, features)."""
    B, L, C = h.shape
    side = int(round(L**0.5))
    if how == "mean":
        return h.mean(dim=1)
    grid = h.reshape(B, side, side, C).permute(0, 3, 1, 2)
    if how == "grid4":
        return F.adaptive_avg_pool2d(grid, 4).reshape(B, -1)
    if how == "meanstd":
        return torch.cat([h.mean(1), h.std(1)], dim=1)
    raise ValueError(how)


@dataclass
class Extractor:
    model: torch.nn.Module
    layers: dict  # readable name -> (module path, index into a tuple output)
    poolings: tuple = ("mean", "grid4")
    _store: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        self.model.eval()
        self._hooks = []
        for name, (path, idx) in self.layers.items():
            mod = self.model.get_submodule(path)
            self._hooks.append(mod.register_forward_hook(self._make_hook(name, idx)))

    def _make_hook(self, name, idx):
        def hook(_m, _i, out):
            t = out[idx] if isinstance(out, tuple) else out
            self._store[name] = {p: pool_tokens(t.detach().float(), p).cpu() for p in self.poolings}
        return hook

    def remove(self):
        for h in self._hooks:
            h.remove()


# ---------------------------------------------------------------- Poseidon (scOT)

POSEIDON_MEAN = torch.tensor([0.80, 0.0, 0.0, 0.0]).view(1, 4, 1, 1)
POSEIDON_STD = torch.tensor([0.31, 0.391, 0.356, 0.185]).view(1, 4, 1, 1)
POSEIDON_LAYERS = {
    "emb": ("embeddings", 0),
    **{f"enc{i}": (f"encoder.layers.{i}", 1) for i in range(4)},
    **{f"dec{i}": (f"decoder.layers.{i}", 1) for i in range(4)},
}


def poseidon_inputs(u, v):
    """Incompressible state -> Poseidon's [rho=1, u, v, p=0] channels, normalised as in pretraining."""
    u = torch.as_tensor(u, dtype=torch.float32)
    v = torch.as_tensor(v, dtype=torch.float32)
    rho = torch.ones_like(u)
    p = torch.zeros_like(u)
    x = torch.stack([rho, u, v, p], dim=1)
    return (x - POSEIDON_MEAN) / POSEIDON_STD


def poseidon_outputs_to_uv(y):
    y = y * POSEIDON_STD + POSEIDON_MEAN
    return y[:, 1].numpy(), y[:, 2].numpy()


def load_poseidon(size="T", pretrained=True, seed=0, shuffle=False):
    """pretrained=False: fresh init (HF, std 0.02). shuffle=True: trained weights permuted within
    each tensor, which keeps every tensor's value distribution and norm but destroys what was learned."""
    from scOT.model import ScOT, ScOTConfig

    repo = f"camlab-ethz/Poseidon-{size}"
    if shuffle:
        model = ScOT.from_pretrained(repo).eval()
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in model.parameters():
                flat = p.view(-1)
                flat.copy_(flat[torch.randperm(flat.numel(), generator=g)])
        return model
    if pretrained:
        return ScOT.from_pretrained(repo).eval()
    cfg = ScOTConfig.from_pretrained(repo)
    torch.manual_seed(seed)
    return ScOT._from_config(cfg).eval()


@torch.no_grad()
def run_poseidon(model, u, v, lead_time, batch=16, poolings=("mean", "grid4")):
    """Returns ({layer: {pooling: (N, F)}}, predicted u, predicted v)."""
    ex = Extractor(model, POSEIDON_LAYERS, poolings)
    feats = {k: {p: [] for p in poolings} for k in POSEIDON_LAYERS}
    pu, pv = [], []
    for s in range(0, len(u), batch):
        x = poseidon_inputs(u[s:s + batch], v[s:s + batch])
        t = torch.full((x.shape[0],), float(lead_time))
        y = model(pixel_values=x, time=t).output
        a, b = poseidon_outputs_to_uv(y)
        pu.append(a)
        pv.append(b)
        for k in POSEIDON_LAYERS:
            for p in poolings:
                feats[k][p].append(ex._store[k][p])
    ex.remove()
    feats = {k: {p: torch.cat(feats[k][p]).numpy() for p in poolings} for k in feats}
    return feats, np.concatenate(pu), np.concatenate(pv)


# ---------------------------------------------------------------- DPOT

DPOT_SIZES = {  # from the released checkpoints (hzk17/DPOT) and the README table
    "Ti": dict(embed_dim=512, depth=4, n_blocks=4, mlp_ratio=1),
    "S": dict(embed_dim=1024, depth=6, n_blocks=8, mlp_ratio=1),
    "M": dict(embed_dim=1024, depth=12, n_blocks=8, mlp_ratio=4),
}
DPOT_FRAME_SPACING = 0.4  # chosen by the plausibility test, see README


def load_dpot(size="S", pretrained=True, seed=0, shuffle=False):
    """DPOT needs its repo on the path (github.com/HaoZhongkai/DPOT)."""
    from huggingface_hub import hf_hub_download
    from models.dpot import DPOTNet

    torch.manual_seed(seed)
    model = DPOTNet(img_size=128, patch_size=8, mixing_type="afno", in_channels=4, out_channels=4,
                    in_timesteps=10, out_timesteps=1, out_layer_dim=32, modes=32, n_cls=12,
                    normalize=False, **DPOT_SIZES[size])
    if pretrained or shuffle:
        sd = torch.load(hf_hub_download("hzk17/DPOT", f"model_{size}.pth"), map_location="cpu",
                        weights_only=False)["model"]
        model.load_state_dict(sd)
    if shuffle:
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in model.parameters():
                flat = p.view(-1)
                flat.copy_(flat[torch.randperm(flat.numel(), generator=g)])
    return model.eval()


def dpot_layers(depth):
    # time_agg output is channel-last (B, X, Y, C); block outputs are channel-first (B, C, X, Y)
    return {"tagg": "time_agg_layer", **{f"blk{i}": f"blocks.{i}" for i in range(depth)}}


@torch.no_grad()
def run_dpot(model, u_hist, v_hist, spacing=DPOT_FRAME_SPACING, batch=4, poolings=("mean", "grid4")):
    """u_hist, v_hist: (N, 10, 128, 128) frames spaced `spacing` apart.

    Adapter (Navier-Stokes similarity): a flow shown at frame spacing D and scaled by D is the
    same flow at frame spacing 1, the unit of DPOT's FNO pretraining data. Input = vorticity in
    channel 0, the other channels padded with ones as in DPOT's own data pipeline.
    Returns ({layer: {pooling: (N, F)}}, predicted u, predicted v) at the next frame.
    """
    from platonic_pde.ns2d import Grid, _rfft, velocity_from_vorticity_hat, vorticity_from_velocity

    g = Grid(u_hist.shape[-1])
    depth = len(model.blocks)
    names = dpot_layers(depth)
    store = {}
    hooks = []
    for k, path in names.items():
        def hook(_m, _i, out, k=k):
            t = out.detach().float()
            t = t.flatten(1, 2) if k == "tagg" else t.flatten(2).transpose(1, 2)  # -> (B, L, C)
            store[k] = {p: pool_tokens(t, p) for p in poolings}
        hooks.append(model.get_submodule(path).register_forward_hook(hook))
    feats = {k: {p: [] for p in poolings} for k in names}
    pu, pv = [], []
    for s in range(0, len(u_hist), batch):
        uh, vh = u_hist[s:s + batch].astype(np.float64), v_hist[s:s + batch].astype(np.float64)
        w = np.stack([vorticity_from_velocity(uh[:, t], vh[:, t], g) for t in range(uh.shape[1])], axis=-1)
        x = np.ones((*w.shape, 4), np.float32)          # B, X, Y, T, C
        x[..., 0] = w * spacing
        y = model(torch.from_numpy(x))
        y = (y[0] if isinstance(y, tuple) else y)[..., 0, 0].numpy() / spacing
        a, b = velocity_from_vorticity_hat(_rfft(y.astype(np.float64)), g)
        pu.append(a.astype(np.float32)); pv.append(b.astype(np.float32))
        for k in names:
            for p in poolings:
                feats[k][p].append(store[k][p])
    for h in hooks:
        h.remove()
    feats = {k: {p: torch.cat(feats[k][p]).numpy() for p in poolings} for k in feats}
    return feats, np.concatenate(pu), np.concatenate(pv)
