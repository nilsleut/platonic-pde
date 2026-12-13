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
