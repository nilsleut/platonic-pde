"""Fourth classical description block «sf» (PREREG.md, pre-registration 2, Test 2).

Computed from the input field (u, v) of each stimulus on the periodic unit square, grid convention of
platonic_pde.ns2d: x is array axis -2, y is axis -1, u is the x-velocity, v the y-velocity.

Features (66 per stimulus):
- velocity structure functions at SEPARATIONS (8 log-spaced integers from 1 to 32 grid cells),
  each averaged over both axes:
    S2 longitudinal  <(du_L)^2>,  S2 transverse <(du_T)^2>,  S3 longitudinal <(du_L)^3>,  S4 longitudinal <(du_L)^4>
  with du_L = u(x+r) - u(x) along x and v(y+r) - v(y) along y; du_T = v(x+r) - v(x) and u(y+r) - u(y).
- vorticity structure function S2 <(dw)^2>, same separations, averaged over both axes.
- vorticity histogram: 16 bins over [-4 sigma, +4 sigma] of the stimulus' own vorticity, as the fraction
  of grid points per bin (points outside the range are not counted), plus sigma, skewness <w'^3>/sigma^3
  and kurtosis <w'^4>/sigma^4 (not excess).
- coherent vortices: connected regions of |w| > 2 sigma, 4-connectivity with periodic wrap-around;
  number of regions, mean area and largest area (in grid cells), and max |w| over the regions.
- global: energy 1/2 <u^2 + v^2>, enstrophy 1/2 <w^2>, palinstrophy 1/2 <|grad w|^2> (spectral gradient).

sf_block() returns the raw feature matrix; decompose.py log-transforms the strictly positive columns,
standardises and reduces it to K_SF principal components.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from platonic_pde.ns2d import Grid, vorticity_from_velocity

SEPARATIONS = np.unique(np.round(np.logspace(0, np.log10(32), 8)).astype(int))  # [1 2 3 4 7 12 20 32]
assert len(SEPARATIONS) == 8


def _incr(a, r, axis):
    return np.roll(a, -r, axis=axis) - a


def structure_functions(u, v, w, seps=SEPARATIONS):
    """u, v, w: (n, n) for one stimulus. Returns dict of arrays of length len(seps)."""
    out = {k: [] for k in ("S2L", "S2T", "S3L", "S4L", "S2w")}
    for r in seps:
        dl = (_incr(u, r, -2), _incr(v, r, -1))
        dt = (_incr(v, r, -2), _incr(u, r, -1))
        dw = (_incr(w, r, -2), _incr(w, r, -1))
        out["S2L"].append(np.mean([np.mean(d**2) for d in dl]))
        out["S2T"].append(np.mean([np.mean(d**2) for d in dt]))
        out["S3L"].append(np.mean([np.mean(d**3) for d in dl]))
        out["S4L"].append(np.mean([np.mean(d**4) for d in dl]))
        out["S2w"].append(np.mean([np.mean(d**2) for d in dw]))
    return {k: np.array(v) for k, v in out.items()}


def periodic_label(mask):
    """Connected components (4-connectivity) of a 2D boolean mask on a torus. Returns (labels, count)."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return lab, 0
    parent = np.arange(n + 1)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in ((lab[0, :], lab[-1, :]), (lab[:, 0], lab[:, -1])):
        for i, j in zip(a, b):
            if i and j:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(n + 1)])
    _, new = np.unique(roots, return_inverse=True)   # root 0 (background) maps to 0
    lab = new[lab]
    return lab, int(new.max())


def vortex_stats(w):
    s = w.std()
    lab, n = periodic_label(np.abs(w) > 2 * s)
    if n == 0:
        return np.array([0.0, 0.0, 0.0, 0.0])
    areas = np.bincount(lab.ravel())[1:]
    return np.array([n, areas.mean(), areas.max(), np.abs(w[lab > 0]).max()], dtype=np.float64)


def vorticity_hist(w, nbins=16):
    s = w.std()
    wc = w - w.mean()
    h, _ = np.histogram(w, bins=nbins, range=(-4 * s, 4 * s))
    return np.concatenate([h / w.size, [s, (wc**3).mean() / s**3, (wc**4).mean() / s**4]])


def sf_block(u, v, g: Grid | None = None):
    """u, v: (N, n, n) input velocities. Returns (N, 66) raw sf features."""
    u = np.asarray(u, np.float64)
    v = np.asarray(v, np.float64)
    g = g or Grid(u.shape[-1])
    w = vorticity_from_velocity(u, v, g)
    rows = []
    for i in range(len(u)):
        sf = structure_functions(u[i], v[i], w[i])
        wh = np.fft.rfft2(w[i])
        wx = np.fft.irfft2(1j * g.kx * wh, s=w[i].shape)
        wy = np.fft.irfft2(1j * g.ky * wh, s=w[i].shape)
        glob = [0.5 * np.mean(u[i] ** 2 + v[i] ** 2), 0.5 * np.mean(w[i] ** 2), 0.5 * np.mean(wx**2 + wy**2)]
        rows.append(np.concatenate([sf["S2L"], sf["S2T"], sf["S3L"], sf["S4L"], sf["S2w"],
                                    vorticity_hist(w[i]), vortex_stats(w[i]), glob]))
    return np.array(rows)
