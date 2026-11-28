"""Cell-centred Lagrangian hydrodynamics: every variable in the cell, velocity from a
nodal solver.

The staggered scheme of lagrange.py puts velocity on the nodes because that is what moves
the mesh. Cell-centred hydrodynamics (CCH) refuses the staggering: rho, u, eps all live at
the cell centre, there are no nodal masses and no dual mesh. The mesh still has to move,
so the node velocity has to come from somewhere - and it comes from solving a **Riemann
problem at each node**, between the cells that surround it.

Two structural consequences, both measurable in notebook 27:

- The conserved variable is **total** specific energy E = eps + u^2/2, and the update is in
  flux form, so total energy conservation is a telescoping sum exactly as in notebook 13 -
  not the compatibility argument of notebook 18 S2. Internal energy is then *recovered* as
  eps = E - u^2/2, which can go negative.
- The nodal solver is dissipative in its own right, so no artificial viscosity is needed.

In 1D the nodal solver is the acoustic (Dukowicz) Riemann solver. In 2D it becomes a
genuinely multi-dimensional problem at each vertex, which is the hard part of the method
and what GLACE and EUCCLHYD are about.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .euler import RIEMANN


@dataclass
class CellCentredState:
    """Node coordinates (nx+1) and cell-centred rho, u, eps, mass (nx each)."""

    x: np.ndarray
    rho: np.ndarray
    u: np.ndarray
    ei: np.ndarray
    mc: np.ndarray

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

    def sound_speed(self, gamma: float) -> np.ndarray:
        return np.sqrt(np.maximum(gamma * (gamma - 1.0) * self.ei, 0.0))

    def total_specific_energy(self) -> np.ndarray:
        return self.ei + 0.5 * self.u ** 2

    def kinetic_energy(self) -> float:
        return float(0.5 * np.sum(self.mc * self.u ** 2))

    def internal_energy(self) -> float:
        return float(np.sum(self.mc * self.ei))

    def total_energy(self) -> float:
        return float(np.sum(self.mc * self.total_specific_energy()))

    def momentum(self) -> float:
        return float(np.sum(self.mc * self.u))

    def entropy(self, gamma: float) -> float:
        p = self.pressure(gamma)
        return float(np.sum(self.mc * np.log(np.maximum(p, 1e-300) / self.rho ** gamma)))


def cch_init(name: str, nx: int, gamma: float = 1.4, x0: float = 0.0, x1: float = 1.0):
    """Build a cell-centred state from a named Riemann problem. Returns (state, t_end)."""
    rl, ul, pl, rr, ur, pr, xi, t_end = RIEMANN[name]
    x = np.linspace(x0, x1, nx + 1)
    xc = 0.5 * (x[:-1] + x[1:])
    rho = np.where(xc > xi, rr, rl)
    p = np.where(xc > xi, pr, pl)
    u = np.where(xc > xi, ur, ul).astype(float)
    ei = p / ((gamma - 1.0) * rho)
    return CellCentredState(x=x, rho=rho, u=u, ei=ei, mc=rho * np.diff(x)), t_end


def acoustic_nodal_solver(rho, u, p, cs, left_bc: str = "free", right_bc: str = "free",
                          piston: float = 0.0):
    """Solve a Riemann problem at every node. Returns (u_star, p_star), length nx+1.

    The acoustic solver linearises about each side's own state, using the impedance
    z = rho * c. Matching the two acoustic characteristics

        p* + z_L u* = p_L + z_L u_L        (left-running)
        p* - z_R u* = p_R - z_R u_R        (right-running)

    gives the node velocity and pressure directly, with no iteration:

        u* = (p_L - p_R + z_L u_L + z_R u_R) / (z_L + z_R)
        p* = (z_R p_L + z_L p_R + z_L z_R (u_L - u_R)) / (z_L + z_R)

    This is the 1D nodal solver. Its 2D counterpart has to reconcile several cells meeting
    at one vertex and is the substance of the GLACE and EUCCLHYD schemes.
    """
    z = rho * cs
    zl, zr = z[:-1], z[1:]
    denom = np.maximum(zl + zr, 1e-300)
    u_star = np.empty(len(rho) + 1)
    p_star = np.empty(len(rho) + 1)
    u_star[1:-1] = (p[:-1] - p[1:] + zl * u[:-1] + zr * u[1:]) / denom
    p_star[1:-1] = (zr * p[:-1] + zl * p[1:] + zl * zr * (u[:-1] - u[1:])) / denom

    for side, kind, idx, cell in ((0, left_bc, 0, 0), (1, right_bc, -1, -1)):
        if kind == "wall":
            u_star[idx] = 0.0
            # a rigid wall: the reflected acoustic relation fixes the pressure
            sign = +1.0 if side == 0 else -1.0
            p_star[idx] = p[cell] + sign * z[cell] * u[cell]
        elif kind == "piston":
            u_star[idx] = piston
            sign = +1.0 if side == 0 else -1.0
            p_star[idx] = p[cell] + sign * z[cell] * (u[cell] - piston)
        elif kind == "free":
            u_star[idx] = u[cell]
            p_star[idx] = p[cell]
        else:
            raise ValueError(f"unknown boundary condition {kind!r}")
    return u_star, p_star


def cch_timestep(st: CellCentredState, gamma: float, courant: float, dt_prev: float,
                 growth: float = 1.2) -> float:
    """Acoustic CFL on the cell size, with the same growth cap as the staggered scheme."""
    cs = st.sound_speed(gamma)
    return float(min(np.min(courant * st.volumes / np.maximum(cs + np.abs(st.u), 1e-300)),
                     growth * dt_prev))


def cch_step(st: CellCentredState, gamma: float, dt: float, left_bc: str = "free",
             right_bc: str = "free", piston: float = 0.0) -> CellCentredState:
    """One cell-centred step. Note what is updated: momentum and **total** energy.

    Internal energy is not evolved - it is recovered from eps = E - u^2/2 afterwards,
    which is exactly where the scheme can produce a negative value (notebook 27 S7a).
    """
    p = st.pressure(gamma)
    u_star, p_star = acoustic_nodal_solver(st.rho, st.u, p, st.sound_speed(gamma),
                                           left_bc, right_bc, piston)

    # momentum and total energy, both in flux form over the cell's two nodes
    u_new = st.u - dt / st.mc * (p_star[1:] - p_star[:-1])
    E_new = (st.total_specific_energy()
             - dt / st.mc * (p_star[1:] * u_star[1:] - p_star[:-1] * u_star[:-1]))

    x_new = st.x + dt * u_star                     # the mesh moves at the nodal velocity
    rho_new = st.mc / np.diff(x_new)
    ei_new = E_new - 0.5 * u_new ** 2              # the recovery step

    return replace(st, x=x_new, rho=rho_new, u=u_new, ei=ei_new)


def cch_solve(st: CellCentredState, gamma: float, t_end: float, courant: float = 0.25,
              dt0: float = 1e-6, floor_internal_energy: bool = False, **kw):
    """Advance to t_end. Returns (state, steps, n_negative).

    `n_negative` counts steps at which the recovery produced a negative internal energy
    anywhere - the diagnostic for S7a. With `floor_internal_energy` those are clamped to
    zero, which keeps the run alive and silently breaks energy conservation.
    """
    dt, t, n, n_neg = dt0, 0.0, 0, 0
    while t < t_end:
        dt = min(cch_timestep(st, gamma, courant, dt), t_end - t)
        st = cch_step(st, gamma, dt, **kw)
        if np.any(st.ei < 0.0):
            n_neg += 1
            if floor_internal_energy:
                st = replace(st, ei=np.maximum(st.ei, 0.0))
        t += dt
        n += 1
        if np.any(st.volumes <= 0.0) or not np.all(np.isfinite(st.rho)):
            break
    return st, n, n_neg
