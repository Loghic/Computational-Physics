"""Staggered Lagrangian hydrodynamics in 1D, after refs/PF2/lagr_stag.m.

The mesh moves with the fluid, so there is no advection term at all: mass inside a cell
is constant and density follows from geometry alone, rho = m / V. Velocity lives on the
nodes (it moves them); thermodynamic state lives in the cells. That staggering is what
makes the scheme *compatible*: the same pressure and the same time-centred velocity
appear in the momentum and the internal energy equation, so kinetic energy lost by the
nodes is exactly the internal energy gained by the cells.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .euler import RIEMANN


@dataclass
class LagrangianState:
    """Node-centred (nx+1) and cell-centred (nx) arrays of a staggered 1D mesh."""

    x: np.ndarray            # node coordinates
    u: np.ndarray            # node velocities
    mn: np.ndarray           # node masses (fixed for all time)
    rho: np.ndarray          # cell densities
    ei: np.ndarray           # cell specific internal energies
    mc: np.ndarray           # cell masses (fixed for all time)

    @property
    def nx(self) -> int:
        return len(self.mc)

    @property
    def volumes(self) -> np.ndarray:
        return np.diff(self.x)

    @property
    def centres(self) -> np.ndarray:
        return 0.5 * (self.x[:-1] + self.x[1:])

    def pressure(self, gamma: float) -> np.ndarray:
        return (gamma - 1.0) * self.rho * self.ei

    def kinetic_energy(self) -> float:
        return float(0.5 * np.sum(self.mn * self.u ** 2))

    def internal_energy(self) -> float:
        return float(np.sum(self.mc * self.ei))

    def total_energy(self) -> float:
        return self.kinetic_energy() + self.internal_energy()

    def entropy(self, gamma: float) -> float:
        """Mass-weighted sum of ln(p / rho^gamma): a scheme must never decrease it."""
        p = self.pressure(gamma)
        return float(np.sum(self.mc * np.log(np.maximum(p, 1e-300) / self.rho ** gamma)))


def lagrangian_init(name: str, nx: int, gamma: float = 1.4,
                    x0: float = 0.0, x1: float = 1.0):
    """Build a staggered state from a named Riemann problem. Returns (state, t_end)."""
    rl, ul, pl, rr, ur, pr, xi, t_end = RIEMANN[name]
    x = np.linspace(x0, x1, nx + 1)
    xc = 0.5 * (x[:-1] + x[1:])
    rho = np.where(xc > xi, rr, rl)
    p = np.where(xc > xi, pr, pl)
    ei = p / ((gamma - 1.0) * rho)
    mc = rho * np.diff(x)
    u = np.where(x > xi, ur, ul).astype(float)
    # a node carries half of each cell it touches
    mn = np.zeros(nx + 1)
    mn[1:-1] = 0.5 * (mc[:-1] + mc[1:])
    mn[0], mn[-1] = 0.5 * mc[0], 0.5 * mc[-1]
    return LagrangianState(x=x, u=u, mn=mn, rho=rho, ei=ei, mc=mc), t_end


def kuropatenko(rho: np.ndarray, du: np.ndarray, ei: np.ndarray,
                gamma: float) -> np.ndarray:
    """Artificial viscosity, active only in compression (du < 0).

    A shock has no width, so an inviscid scheme has nothing to resolve it with and rings.
    Kuropatenko's modulus interpolates between the weak-shock (acoustic, linear in du)
    and strong-shock (quadratic in du) limits:

        q = rho (g4 du - sqrt(g4^2 du^2 + c^2)) du,   g4 = (gamma + 1)/4

    which reduces to -rho c du for |du| << c and to -2 g4 rho du^2 for |du| >> c.
    """
    cs2 = (gamma - 1.0) * gamma * ei
    g4 = (gamma + 1.0) / 4.0
    q = rho * (g4 * du - np.sqrt(g4 ** 2 * du ** 2 + cs2)) * du
    return np.where(du >= 0.0, 0.0, q)


def lagrangian_timestep(st: LagrangianState, gamma: float, courant: float,
                        dt_prev: float, growth: float = 1.2) -> float:
    """Acoustic CFL limit over the cells, with a cap on how fast dt may grow."""
    cs = np.sqrt((gamma - 1.0) * gamma * np.maximum(st.ei, 1e-300))
    return float(min(np.min(courant * st.volumes / cs), growth * dt_prev))


def _apply_bc(u_new: np.ndarray, kind: str, value: float, left: bool) -> None:
    """Node velocity boundary condition, applied in place."""
    i, nb = (0, 1) if left else (-1, -2)
    if kind == "free":
        u_new[i] = u_new[nb]          # zero gradient: the end just follows
    elif kind == "wall":
        u_new[i] = 0.0                # rigid, reflecting, and does no work
    elif kind == "piston":
        u_new[i] = value              # driven at a prescribed speed
    else:
        raise ValueError(f"unknown boundary condition {kind!r}")


def lagrangian_step(st: LagrangianState, gamma: float, dt: float,
                    viscosity: bool = True, left_bc: str = "free",
                    right_bc: str = "free", piston: float = 0.0) -> LagrangianState:
    """One compatible staggered step: momentum, mesh motion, geometry, energy."""
    p = st.pressure(gamma)
    du = np.diff(st.u)
    q = kuropatenko(st.rho, du, st.ei, gamma) if viscosity else np.zeros_like(p)
    P = p + q

    # momentum: the node is pushed by the pressure difference across it
    u_new = np.empty_like(st.u)
    u_new[1:-1] = st.u[1:-1] - dt / st.mn[1:-1] * (P[1:] - P[:-1])
    _apply_bc(u_new, left_bc, piston, left=True)
    _apply_bc(u_new, right_bc, piston, left=False)

    # mesh motion with the time-centred velocity - this is what makes it second order
    u_half = 0.5 * (st.u + u_new)
    x_new = st.x + dt * u_half

    # geometry gives the new density; no advection, no mass flux, no error
    rho_new = st.mc / np.diff(x_new)

    # internal energy: the SAME P and the SAME u_half as the momentum equation
    ei_new = st.ei - dt * P * np.diff(u_half) / st.mc

    return replace(st, x=x_new, u=u_new, rho=rho_new, ei=ei_new)


def lagrangian_solve(st: LagrangianState, gamma: float, t_end: float,
                     courant: float = 0.25, dt0: float = 1e-6, **kw):
    """Advance to t_end. Returns (state, steps). Stops early if a cell inverts."""
    dt = dt0
    t, n = 0.0, 0
    while t < t_end:
        dt = min(lagrangian_timestep(st, gamma, courant, dt), t_end - t)
        st = lagrangian_step(st, gamma, dt, **kw)
        t += dt
        n += 1
        if np.any(st.volumes <= 0.0) or not np.all(np.isfinite(st.rho)):
            break
    return st, n
