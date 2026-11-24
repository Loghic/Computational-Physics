"""Lennard-Jones pair interaction in reduced units (epsilon = sigma = m = 1)."""

from __future__ import annotations

import numpy as np


def minimum_image(dr: np.ndarray, box: float | np.ndarray) -> np.ndarray:
    """Map separation vectors into [-box/2, box/2) — the nearest periodic copy."""
    return dr - box * np.round(dr / box)


def lj_potential(r: np.ndarray, rcut: float = 2.5, shift: bool = True) -> np.ndarray:
    """Pair potential 4(r^-12 - r^-6), truncated at rcut and optionally shifted to zero there."""
    inv6 = r ** -6.0
    u = 4.0 * inv6 * (inv6 - 1.0)
    if shift:
        c6 = rcut ** -6.0
        u = u - 4.0 * c6 * (c6 - 1.0)
    return np.where(r < rcut, u, 0.0)


def lj_forces(pos: np.ndarray, box: float, rcut: float = 2.5,
              shift: bool = True) -> tuple[np.ndarray, float]:
    """Forces on every particle and the total potential energy.

    pos is (N, dim) inside a cubic periodic box of edge `box`.
    Returns (forces (N, dim), potential energy).

    ponytail: all-pairs O(N^2), which is the point - the notebook measures this scaling
    against the tree code. Swap in a cell list if N ever needs to exceed a few thousand.
    """
    dr = pos[:, None, :] - pos[None, :, :]
    dr = minimum_image(dr, box)
    r2 = np.einsum("ijk,ijk->ij", dr, dr)
    np.fill_diagonal(r2, np.inf)  # a particle does not interact with itself

    inside = (r2 < rcut * rcut) & (r2 > 0.0)
    inv2 = np.zeros_like(r2)
    np.divide(1.0, r2, out=inv2, where=inside)  # masked: never divides by a zero separation
    inv6 = inv2 ** 3

    # dU/dr = -24 (2 r^-12 - r^-6) / r  ->  F_ij = 24 (2 r^-12 - r^-6) / r^2 * dr_ij
    coef = 24.0 * inv2 * inv6 * (2.0 * inv6 - 1.0)
    forces = np.einsum("ij,ijk->ik", coef, dr)

    u = 4.0 * inv6 * (inv6 - 1.0)
    if shift:
        c6 = rcut ** -6.0
        u = np.where(inside, u - 4.0 * c6 * (c6 - 1.0), 0.0)
    energy = 0.5 * float(np.sum(u))  # 0.5 because every pair appears twice
    return forces, energy
