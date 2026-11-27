"""Finite differences for the 1D heat equation u_t = alpha u_xx, Dirichlet ends."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def laplacian_matrix(n_interior: int, dx: float) -> sp.csr_matrix:
    """The (1, -2, 1)/dx^2 second-difference operator on interior nodes."""
    return sp.diags([1.0, -2.0, 1.0], [-1, 0, 1],
                    shape=(n_interior, n_interior), format="csr") / dx ** 2


def heat_explicit(u: np.ndarray, alpha: float, dt: float, dx: float, steps: int) -> np.ndarray:
    """FTCS: forward in time, centred in space. Explicit, O(dt) + O(dx^2).

    Stable only for r = alpha dt / dx^2 <= 1/2. Each step is one sweep, no solve.
    """
    u = u.copy()
    r = alpha * dt / dx ** 2
    for _ in range(steps):
        u[1:-1] = u[1:-1] + r * (u[2:] - 2.0 * u[1:-1] + u[:-2])
    return u


def heat_implicit(u: np.ndarray, alpha: float, dt: float, dx: float, steps: int) -> np.ndarray:
    """BTCS: backward in time. Unconditionally stable, still only O(dt) in time.

    Costs one tridiagonal solve per step, which is O(n) - so stability is nearly free.
    """
    u = u.copy()
    n = u.size - 2
    r = alpha * dt / dx ** 2
    a = sp.identity(n, format="csr") - r * dx ** 2 * laplacian_matrix(n, dx)
    solve = spla.factorized(a.tocsc())
    for _ in range(steps):
        rhs = u[1:-1].copy()
        rhs[0] += r * u[0]
        rhs[-1] += r * u[-1]
        u[1:-1] = solve(rhs)
    return u


def heat_crank_nicolson(u: np.ndarray, alpha: float, dt: float, dx: float,
                        steps: int) -> np.ndarray:
    """The average of explicit and implicit: unconditionally stable and O(dt^2).

    The best of both on paper. Its weakness is that it only damps high frequencies
    weakly, so a discontinuous initial condition rings - see notebook 12.
    """
    u = u.copy()
    n = u.size - 2
    r = alpha * dt / dx ** 2
    eye = sp.identity(n, format="csr")
    lap = r * dx ** 2 * laplacian_matrix(n, dx)
    solve = spla.factorized((eye - 0.5 * lap).tocsc())
    rhs_op = (eye + 0.5 * lap)
    for _ in range(steps):
        rhs = rhs_op @ u[1:-1]
        rhs[0] += r * u[0]
        rhs[-1] += r * u[-1]
        u[1:-1] = solve(rhs)
    return u


def amplification(scheme: str, r, k_dx):
    """Von Neumann amplification factor per step for a Fourier mode exp(i k x).

    Substituting u_j^n = g^n exp(i k j dx) into each scheme gives these. |g| <= 1 for
    every mode is exactly the stability condition.
    """
    r = np.asarray(r, dtype=float)
    s = np.sin(np.asarray(k_dx) / 2.0) ** 2
    if scheme == "explicit":
        return 1.0 - 4.0 * r * s
    if scheme == "implicit":
        return 1.0 / (1.0 + 4.0 * r * s)
    if scheme == "crank-nicolson":
        return (1.0 - 2.0 * r * s) / (1.0 + 2.0 * r * s)
    raise ValueError(f"unknown scheme {scheme!r}")
