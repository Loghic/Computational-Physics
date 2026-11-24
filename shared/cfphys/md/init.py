"""Initial conditions for a periodic Lennard-Jones box."""

from __future__ import annotations

import numpy as np


def cubic_lattice(n_side: int, density: float, dim: int = 3) -> tuple[np.ndarray, float]:
    """Place n_side**dim particles on a simple cubic lattice at the given number density.

    Starting from a lattice rather than random positions avoids particles landing
    on top of each other, where the r^-12 term would produce an enormous force.
    """
    n = n_side ** dim
    box = (n / density) ** (1.0 / dim)
    axis = (np.arange(n_side) + 0.5) * (box / n_side)
    grid = np.meshgrid(*([axis] * dim), indexing="ij")
    pos = np.stack([g.ravel() for g in grid], axis=1)
    return pos, box


def maxwell_velocities(n: int, temperature: float, dim: int = 3,
                       rng: np.random.Generator | None = None) -> np.ndarray:
    """Velocities drawn from Maxwell-Boltzmann at `temperature` (reduced units, m = 1).

    Each Cartesian component is independent and normal with variance kT/m.
    """
    rng = np.random.default_rng() if rng is None else rng
    return rng.normal(0.0, np.sqrt(temperature), size=(n, dim))


def remove_drift(vel: np.ndarray) -> np.ndarray:
    """Subtract the centre-of-mass velocity so the box does not translate."""
    return vel - vel.mean(axis=0)
