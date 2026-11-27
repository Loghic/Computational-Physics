"""Finite volume methods for conservation laws in 1D, periodic grid."""

from __future__ import annotations

import numpy as np

LIMITERS = {
    "none": lambda r: np.ones_like(r),                       # pure Lax-Wendroff
    "zero": lambda r: np.zeros_like(r),                      # pure upwind
    "minmod": lambda r: np.maximum(0.0, np.minimum(1.0, r)),
    "vanleer": lambda r: (r + np.abs(r)) / (1.0 + np.abs(r)),
    "mc": lambda r: np.maximum(0.0, np.minimum(np.minimum(2.0 * r, 0.5 * (1.0 + r)), 2.0)),
    "superbee": lambda r: np.maximum(0.0, np.maximum(np.minimum(2.0 * r, 1.0),
                                                     np.minimum(r, 2.0))),
}


def _smoothness(u: np.ndarray) -> np.ndarray:
    """r_j = (u_j - u_{j-1}) / (u_{j+1} - u_j): how smooth the solution is at each face."""
    du = np.roll(u, -1) - u                      # difference across face j+1/2
    num = u - np.roll(u, 1)
    return num / np.where(np.abs(du) < 1e-12, 1e-12, du)


def advect_fv(u: np.ndarray, a: float, dt: float, dx: float, steps: int,
              limiter: str = "minmod") -> np.ndarray:
    """Flux-limited finite volume advection of u_t + a u_x = 0, a > 0, periodic.

    The update is exactly
        u_j^{n+1} = u_j^n - (dt/dx) (F_{j+1/2} - F_{j-1/2})
    so whatever leaves one cell enters its neighbour and the total is conserved to
    round-off, whatever the flux function does.

    The flux blends first-order upwind (stable, diffusive) with Lax-Wendroff (second
    order, oscillatory) by a limiter that depends on the local smoothness.
    """
    u = u.copy()
    phi = LIMITERS[limiter]
    nu = a * dt / dx
    for _ in range(steps):
        r = _smoothness(u)
        du = np.roll(u, -1) - u
        # F_{j+1/2} = a u_j  +  0.5 a (1 - nu) phi(r) (u_{j+1} - u_j)
        flux = a * u + 0.5 * a * (1.0 - nu) * phi(r) * du
        u = u - nu / a * (flux - np.roll(flux, 1))
    return u


def burgers_fv(u: np.ndarray, dt: float, dx: float, steps: int,
               conservative: bool = True) -> np.ndarray:
    """Inviscid Burgers, u_t + (u^2/2)_x = 0, by upwind finite volume.

    With conservative=False it instead advances the algebraically equivalent
    non-conservative form u_t + u u_x = 0. The two agree on smooth solutions and
    disagree once a shock forms - see notebook 13.
    """
    u = u.copy()
    for _ in range(steps):
        if conservative:
            f = 0.5 * u ** 2
            f_face = np.where(u > 0.0, f, np.roll(f, -1))        # upwind flux
            u = u - dt / dx * (f_face - np.roll(f_face, 1))
        else:
            du = np.where(u > 0.0, u - np.roll(u, 1), np.roll(u, -1) - u)
            u = u - dt / dx * u * du
    return u


def total_variation(u: np.ndarray) -> float:
    """TV(u) = sum |u_{j+1} - u_j|. A TVD scheme never increases it."""
    return float(np.sum(np.abs(np.roll(u, -1) - u)))
