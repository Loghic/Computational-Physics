"""Continuous chaotic systems."""

from __future__ import annotations

import numpy as np


def lorenz_rhs(state, sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0):
    """Right-hand side of the Lorenz system."""
    x, y, z = state
    return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])


def integrate_rk4(rhs, state0, dt: float, steps: int, **kwargs) -> np.ndarray:
    """Classic fourth-order Runge-Kutta. Returns the trajectory, shape (steps + 1, dim).

    Not symplectic - but the Lorenz system is dissipative, so there is no energy to
    conserve and RK4's accuracy is what matters. Contrast with notebook 06, where the
    system is Hamiltonian and the opposite trade applies.
    """
    state = np.asarray(state0, dtype=float)
    out = np.empty((steps + 1, state.size))
    out[0] = state
    for i in range(steps):
        k1 = rhs(state, **kwargs)
        k2 = rhs(state + 0.5 * dt * k1, **kwargs)
        k3 = rhs(state + 0.5 * dt * k2, **kwargs)
        k4 = rhs(state + dt * k3, **kwargs)
        state = state + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[i + 1] = state
    return out
