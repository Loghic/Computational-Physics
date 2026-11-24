"""Thermostats: ways of coupling an MD system to a heat bath so it samples NVT."""

from __future__ import annotations

import numpy as np

from .verlet import kinetic_energy


def temperature(vel: np.ndarray) -> float:
    """Instantaneous temperature from equipartition, reduced units (k_B = m = 1)."""
    n, dim = vel.shape
    return 2.0 * kinetic_energy(vel) / (dim * n)


def rescale(vel: np.ndarray, t_target: float) -> np.ndarray:
    """Hard velocity rescaling: multiply every velocity so T is exactly t_target.

    Crude. It fixes the mean but destroys the fluctuations, so it does NOT sample the
    canonical ensemble - see notebook 07. Useful only for equilibration.
    """
    t_now = temperature(vel)
    if t_now <= 0.0:
        return vel
    return vel * np.sqrt(t_target / t_now)


def berendsen(t_target: float, tau: float):
    """Berendsen weak coupling: nudge T towards the target with time constant tau.

    Gentler than hard rescaling and widely used for equilibration, but it suppresses
    fluctuations too and so also fails to give the correct canonical distribution.
    """
    def apply(vel, dt):
        t_now = temperature(vel)
        if t_now <= 0.0:
            return vel
        return vel * np.sqrt(1.0 + (dt / tau) * (t_target / t_now - 1.0))
    return apply


def andersen(t_target: float, nu: float, rng: np.random.Generator | None = None):
    """Andersen thermostat: stochastic collisions with a bath.

    Each particle has probability nu*dt per step of having its velocity redrawn from
    Maxwell-Boltzmann at t_target. This one DOES sample the canonical ensemble exactly,
    at the cost of interrupting the dynamics - transport coefficients measured under it
    are wrong.
    """
    rng = np.random.default_rng() if rng is None else rng

    def apply(vel, dt):
        hit = rng.random(len(vel)) < nu * dt
        if hit.any():
            vel = vel.copy()
            vel[hit] = rng.normal(0.0, np.sqrt(t_target), size=(int(hit.sum()), vel.shape[1]))
        return vel
    return apply
