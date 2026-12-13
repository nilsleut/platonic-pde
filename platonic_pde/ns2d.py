"""Batched pseudo-spectral solver for 2D incompressible Navier-Stokes (vorticity form).

Domain [0,1]^2, periodic, matching the setup of Poseidon's NS pretraining data
(128x128 grid, final time T=1, 21 snapshots). Arrays are indexed [batch, x, y].

    w_t + u . grad(w) = nu * lap(w),   lap(psi) = -w,   u = psi_y,  v = -psi_x

Time stepping: integrating-factor RK4 (Lawson), 2/3-rule dealiasing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft

TWO_PI = 2.0 * np.pi


@dataclass
class Grid:
    n: int = 128

    def __post_init__(self):
        k = TWO_PI * np.fft.fftfreq(self.n, d=1.0 / self.n)
        kr = TWO_PI * np.fft.rfftfreq(self.n, d=1.0 / self.n)
        self.kx = k[:, None].astype(np.float64)
        self.ky = kr[None, :].astype(np.float64)
        self.k2 = self.kx**2 + self.ky**2
        self.k2_inv = np.where(self.k2 > 0, 1.0 / np.where(self.k2 > 0, self.k2, 1.0), 0.0)
        kmax_x = np.abs(np.fft.fftfreq(self.n, d=1.0 / self.n))[:, None]
        kmax_y = np.abs(np.fft.rfftfreq(self.n, d=1.0 / self.n))[None, :]
        cut = self.n / 3.0
        self.dealias = ((kmax_x < cut) & (kmax_y < cut)).astype(np.float64)
        xs = np.arange(self.n) / self.n
        self.x, self.y = np.meshgrid(xs, xs, indexing="ij")


def _rfft(a):
    return sfft.rfft2(a, workers=-1)


def _irfft(a, n):
    return sfft.irfft2(a, s=(n, n), workers=-1)


def velocity_from_vorticity_hat(w_hat, g: Grid):
    psi_hat = w_hat * g.k2_inv
    u = _irfft(1j * g.ky * psi_hat, g.n)
    v = _irfft(-1j * g.kx * psi_hat, g.n)
    return u, v


def vorticity_from_velocity(u, v, g: Grid):
    return _irfft(1j * g.kx * _rfft(v) - 1j * g.ky * _rfft(u), g.n)


def _nonlinear(w_hat, g: Grid):
    w_hat = w_hat * g.dealias
    psi_hat = w_hat * g.k2_inv
    u = _irfft(1j * g.ky * psi_hat, g.n)
    v = _irfft(-1j * g.kx * psi_hat, g.n)
    wx = _irfft(1j * g.kx * w_hat, g.n)
    wy = _irfft(1j * g.ky * w_hat, g.n)
    return -_rfft(u * wx + v * wy) * g.dealias


def fno_forcing(g: Grid, rotated=False, kvec=None):
    """Constant vorticity forcing of the FNO Navier-Stokes benchmark (Li et al. 2021), used in DPOT's
    pretraining data: f = 0.1 (sin 2pi(x+y) + cos 2pi(x+y)). rotated=True turns it by 90 degrees
    (x+y -> x-y): the same physics, but a direction DPOT never saw in pretraining. kvec=(a, b) uses
    sin/cos 2pi(a x + b y) instead."""
    if kvec is not None:  # other wavevector, e.g. (2, 1): a forcing scale DPOT never saw
        s = kvec[0] * g.x + kvec[1] * g.y
    else:
        s = g.x - g.y if rotated else g.x + g.y
    return 0.1 * (np.sin(TWO_PI * s) + np.cos(TWO_PI * s))


def simulate(w0, nu, g: Grid, t_final=1.0, n_snap=21, dt=1e-3, keep=None, forcing=None):
    """Integrate a batch of initial vorticity fields.

    w0:      (B, n, n) initial vorticity
    nu:      scalar or (B,) viscosity per trajectory
    keep:    snapshot indices to store (default: all n_snap)
    forcing: optional (n, n) constant vorticity source added to the right-hand side
    Returns dict with u, v of shape (B, len(keep), n, n), plus energy and enstrophy (B, len(keep)).
    """
    w0 = np.asarray(w0, dtype=np.float64)
    B = w0.shape[0]
    nu = np.broadcast_to(np.asarray(nu, dtype=np.float64), (B,))[:, None, None]
    keep = list(range(n_snap)) if keep is None else list(keep)
    snap_times = np.linspace(0.0, t_final, n_snap)
    steps_per_snap = int(round((t_final / (n_snap - 1)) / dt))
    dt = (t_final / (n_snap - 1)) / steps_per_snap

    E = np.exp(-nu * g.k2 * dt)
    E2 = np.exp(-nu * g.k2 * dt / 2.0)

    w_hat = _rfft(w0)
    f_hat = 0.0 if forcing is None else _rfft(np.asarray(forcing, dtype=np.float64))[None] * g.dealias

    def nl(wh):
        return _nonlinear(wh, g) + f_hat

    us, vs, en, ens = [], [], [], []

    def record(wh):
        u, v = velocity_from_vorticity_hat(wh, g)
        w = _irfft(wh, g.n)
        us.append(u.astype(np.float32))
        vs.append(v.astype(np.float32))
        en.append(0.5 * (u**2 + v**2).mean(axis=(1, 2)))
        ens.append(0.5 * (w**2).mean(axis=(1, 2)))

    if 0 in keep:
        record(w_hat)
    for s in range(1, max(keep) + 1):
        for _ in range(steps_per_snap):
            a = nl(w_hat)
            b = nl(E2 * (w_hat + 0.5 * dt * a))
            c = nl(E2 * w_hat + 0.5 * dt * b)
            d = nl(E * w_hat + dt * E2 * c)
            w_hat = E * w_hat + dt / 6.0 * (E * a + 2.0 * E2 * (b + c) + d)
        if s in keep:
            record(w_hat)
    return {
        "u": np.stack(us, axis=1),
        "v": np.stack(vs, axis=1),
        "energy": np.stack(en, axis=1),
        "enstrophy": np.stack(ens, axis=1),
        "times": snap_times[keep],
    }


# ---------------------------------------------------------------- initial conditions

def _normalise_velocity_rms(w, g: Grid, target_rms):
    w = w - w.mean(axis=(1, 2), keepdims=True)
    u, v = velocity_from_vorticity_hat(_rfft(w), g)
    rms = np.sqrt((u**2 + v**2).mean(axis=(1, 2), keepdims=True) / 2.0)
    return w * (target_rms / rms)


def ic_sines(B, g: Grid, rng, modes=4, target_rms=0.4):
    """Random stream function as a sum of sine modes (velocity is divergence-free by construction)."""
    psi = np.zeros((B, g.n, g.n))
    for i in range(1, modes + 1):
        for j in range(-modes, modes + 1):
            amp = rng.normal(size=(B, 1, 1)) / (i**2 + j**2)
            phase = rng.uniform(0, TWO_PI, size=(B, 1, 1))
            psi += amp * np.sin(TWO_PI * (i * g.x + j * g.y)[None] + phase)
    w = _irfft(g.k2 * _rfft(psi), g.n)  # w = -lap(psi)
    return _normalise_velocity_rms(w, g, target_rms)


def ic_gauss(B, g: Grid, rng, n_blobs=10, target_rms=0.4):
    """Vorticity as a sum of periodic Gaussian vortices with random sign, position and width."""
    w = np.zeros((B, g.n, g.n))
    for _ in range(n_blobs):
        cx = rng.uniform(0, 1, size=(B, 1, 1))
        cy = rng.uniform(0, 1, size=(B, 1, 1))
        width = rng.uniform(0.04, 0.10, size=(B, 1, 1))
        sign = rng.choice([-1.0, 1.0], size=(B, 1, 1))
        dx = (g.x[None] - cx + 0.5) % 1.0 - 0.5
        dy = (g.y[None] - cy + 0.5) % 1.0 - 0.5
        w += sign * np.exp(-(dx**2 + dy**2) / (2 * width**2))
    return _normalise_velocity_rms(w, g, target_rms)


IC_FAMILIES = {"sines": ic_sines, "gauss": ic_gauss}
