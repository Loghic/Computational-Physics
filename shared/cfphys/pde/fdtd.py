"""1D FDTD on the Yee grid: Maxwell's curl equations, normalised so c = 1 in vacuum."""

from __future__ import annotations

import numpy as np


def fdtd_1d(n_cells: int, steps: int, courant: float = 0.5, source=None,
            eps_r: np.ndarray | None = None, boundary: str = "mur",
            sample_every: int = 1, ez0: np.ndarray | None = None,
            hy0: np.ndarray | None = None):
    """Leapfrog Yee update for Ez and Hy.

    Ez lives at integer nodes and integer times; Hy at half-integer nodes and half-integer
    times. That double staggering is what makes the scheme second order with only
    nearest-neighbour differences, and what makes it exactly reversible.

    courant = c dt / dx. Stability in 1D requires courant <= 1, and courant == 1 is the
    "magic time step" at which the scheme is exact in vacuum.

    boundary: 'mur' first-order absorbing, 'pec' perfect electric conductor (a mirror).
    """
    ez = np.zeros(n_cells) if ez0 is None else np.array(ez0, dtype=float)
    hy = np.zeros(n_cells - 1) if hy0 is None else np.array(hy0, dtype=float)
    eps = np.ones(n_cells) if eps_r is None else np.asarray(eps_r, dtype=float)

    frames = []
    ez_left_old = ez_right_old = 0.0
    # Mur coefficient, using the local wave speed at each end
    coef_l = (courant / np.sqrt(eps[0]) - 1.0) / (courant / np.sqrt(eps[0]) + 1.0)
    coef_r = (courant / np.sqrt(eps[-1]) - 1.0) / (courant / np.sqrt(eps[-1]) + 1.0)

    for n in range(steps):
        hy += courant * (ez[1:] - ez[:-1])                 # H from the curl of E

        ez_left_new_interior = ez[1]
        ez_right_new_interior = ez[-2]
        ez[1:-1] += courant / eps[1:-1] * (hy[1:] - hy[:-1])   # E from the curl of H

        if boundary == "mur":
            ez[0] = ez_left_old + coef_l * (ez[1] - ez[0])
            ez[-1] = ez_right_old + coef_r * (ez[-2] - ez[-1])
            ez_left_old, ez_right_old = ez_left_new_interior, ez_right_new_interior
        else:                                               # PEC: tangential E vanishes
            ez[0] = ez[-1] = 0.0

        if source is not None:
            idx, value = source(n)
            ez[idx] += value

        if n % sample_every == 0:
            frames.append(ez.copy())
    return ez, hy, np.array(frames)


def numerical_dispersion(courant: float, k_dx):
    """Numerical phase velocity / c for the 1D Yee scheme.

    From sin(omega dt / 2) = courant * sin(k dx / 2):
        omega = (2 / dt) arcsin(courant sin(k dx / 2))
    The exact relation would be omega = c k. Returns v_phase / c.
    """
    k_dx = np.asarray(k_dx, dtype=float)
    arg = np.clip(courant * np.sin(k_dx / 2.0), -1.0, 1.0)
    omega_dt = 2.0 * np.arcsin(arg)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(k_dx != 0.0, omega_dt / (courant * k_dx), 1.0)
    return v


def right_moving_pulse(n_cells: int, centre: float, spread: float):
    """Initial Ez, Hy for a pulse travelling in +x, for a scheme with c = 1.

    Hy sits half a cell to the right of Ez and half a step earlier; for a pure
    right-moving wave the two are equal and opposite in this sign convention.
    """
    x = np.arange(n_cells, dtype=float)
    ez = np.exp(-0.5 * ((x - centre) / spread) ** 2)
    x_half = x[:-1] + 0.5
    hy = -np.exp(-0.5 * ((x_half - centre) / spread) ** 2)
    return ez, hy


def gaussian_source(index: int, t0: float, spread: float, amplitude: float = 1.0):
    """A smooth pulse injected at one node - smooth so it has little high-k content."""
    def apply(n):
        return index, amplitude * np.exp(-0.5 * ((n - t0) / spread) ** 2)
    return apply
