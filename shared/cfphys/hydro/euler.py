"""The 1D Euler equations: states, fluxes, classic schemes, and an exact Riemann solver.

Arrays hold the conservative state U = (rho, rho*u, rho*E) with shape (N, 3), sampled at
N equally spaced points - the same layout as Kucharik's reference solver. The Godunov
schemes reinterpret those samples as cell averages, which is the usual abuse and is exact
to first order.
"""

from __future__ import annotations

import numpy as np

# Riemann problems: (rho_l, u_l, p_l, rho_r, u_r, p_r, x_interface, t_end)
RIEMANN = {
    "sod": (1.0, 0.75, 1.0, 0.125, 0.0, 0.1, 0.3, 0.2),
    "rarefactions": (1.0, -2.0, 0.4, 1.0, 2.0, 0.4, 0.5, 0.15),
    "noh": (1.0, 1.0, 1e-6, 1.0, -1.0, 1e-6, 0.5, 1.0),
    "explosion": (1.0, 0.0, 1000.0, 1.0, 0.0, 0.01, 0.5, 0.012),
}


def primitive(U: np.ndarray, gamma: float):
    """(rho, u, e, p, a) from the conservative state. e is specific internal energy."""
    rho = U[:, 0]
    u = U[:, 1] / rho
    e = (U[:, 2] - 0.5 * rho * u ** 2) / rho
    p = (gamma - 1.0) * rho * e
    a = np.sqrt(gamma * np.maximum(p, 0.0) / rho)
    return rho, u, e, p, a


def conservative(rho, u, p, gamma: float) -> np.ndarray:
    """Pack primitive variables into U = (rho, rho u, rho E)."""
    rho, u, p = np.atleast_1d(rho), np.atleast_1d(u), np.atleast_1d(p)
    e = p / rho / (gamma - 1.0)
    return np.stack([rho, rho * u, rho * (e + 0.5 * u ** 2)], axis=-1)


def euler_flux(U: np.ndarray, gamma: float) -> np.ndarray:
    """F(U) = (rho u, rho u^2 + p, u (rho E + p))."""
    rho, u, e, p, _ = primitive(U, gamma)
    E = U[:, 2]
    return np.stack([rho * u, rho * u ** 2 + p, u * (E + p)], axis=-1)


def riemann_init(name: str, n: int, gamma: float = 1.4, x0: float = 0.0, x1: float = 1.0):
    """Initial state for a named Riemann problem. Returns (x, U, t_end)."""
    rl, ul, pl, rr, ur, pr, xi, t_end = RIEMANN[name]
    x = np.linspace(x0, x1, n)
    left = conservative(rl, ul, pl, gamma)[0]
    right = conservative(rr, ur, pr, gamma)[0]
    U = np.where((x > xi)[:, None], right, left)
    return x, U, t_end


def cfl_timestep(U: np.ndarray, gamma: float, dx: float, courant: float) -> float:
    """Largest stable step: dx / max |u| + a, scaled by the Courant number."""
    _, u, _, _, a = primitive(U, gamma)
    return courant * dx / np.max(np.abs(u) + a)


def _free_boundaries(Un: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Zero-gradient ends: copy the first/last interior value outward."""
    Un[0] = Un[1]
    Un[-1] = Un[-2]
    return Un


def lax_friedrichs(U: np.ndarray, gamma: float, dx: float, dt: float) -> np.ndarray:
    """Two-step Lax-Friedrichs. First order, monotone, very diffusive."""
    F = euler_flux(U, gamma)
    U2 = 0.5 * (U[:-1] + U[1:]) - dt / (2 * dx) * (F[1:] - F[:-1])
    F2 = euler_flux(U2, gamma)
    Un = np.empty_like(U)
    Un[1:-1] = 0.5 * (U2[:-1] + U2[1:]) - dt / (2 * dx) * (F2[1:] - F2[:-1])
    return _free_boundaries(Un, U)


def lax_wendroff(U: np.ndarray, gamma: float, dx: float, dt: float) -> np.ndarray:
    """Richtmyer two-step Lax-Wendroff. Second order, and it rings at shocks."""
    F = euler_flux(U, gamma)
    U2 = 0.5 * (U[:-1] + U[1:]) - dt / (2 * dx) * (F[1:] - F[:-1])
    F2 = euler_flux(U2, gamma)
    Un = np.empty_like(U)
    Un[1:-1] = U[1:-1] - dt / dx * (F2[1:] - F2[:-1])
    return _free_boundaries(Un, U)


def hll_flux(U: np.ndarray, gamma: float) -> np.ndarray:
    """HLL approximate Riemann solver: one intermediate state, no contact wave."""
    F = euler_flux(U, gamma)
    _, u, _, _, a = primitive(U, gamma)
    sl = np.minimum(u[:-1] - a[:-1], u[1:] - a[1:])[:, None]
    sr = np.maximum(u[:-1] + a[:-1], u[1:] + a[1:])[:, None]
    star = (sr * F[:-1] - sl * F[1:] + sl * sr * (U[1:] - U[:-1])) / (sr - sl)
    return np.where(sl > 0.0, F[:-1], np.where(sr < 0.0, F[1:], star))


def hllc_flux(U: np.ndarray, gamma: float) -> np.ndarray:
    """HLLC: HLL plus the contact wave, so material interfaces stay sharp."""
    F = euler_flux(U, gamma)
    rho, u, _, p, a = primitive(U, gamma)
    rl, rr = rho[:-1], rho[1:]
    ul, ur = u[:-1], u[1:]
    pl, pr = p[:-1], p[1:]
    sl = np.minimum(ul - a[:-1], ur - a[1:])
    sr = np.maximum(ul + a[:-1], ur + a[1:])
    # contact speed from the momentum jump across both acoustic waves
    ml = rl * (sl - ul)
    mr = rr * (sr - ur)
    ss = (pr - pl + ml * ul - mr * ur) / (ml - mr)

    def star_state(rk, uk, pk, Ek, sk):
        f = rk * (sk - uk) / (sk - ss)
        return np.stack([f, f * ss,
                         f * (Ek / rk + (ss - uk) * (ss + pk / (rk * (sk - uk))))], axis=-1)

    Fl = F[:-1] + sl[:, None] * (star_state(rl, ul, pl, U[:-1, 2], sl) - U[:-1])
    Fr = F[1:] + sr[:, None] * (star_state(rr, ur, pr, U[1:, 2], sr) - U[1:])
    return np.where(sl[:, None] > 0.0, F[:-1],
                    np.where(sr[:, None] < 0.0, F[1:],
                             np.where(ss[:, None] >= 0.0, Fl, Fr)))


def godunov(U: np.ndarray, gamma: float, dx: float, dt: float,
            solver: str = "hll") -> np.ndarray:
    """Finite volume Godunov update with an approximate Riemann solver at each face."""
    Fhat = {"hll": hll_flux, "hllc": hllc_flux}[solver](U, gamma)
    Un = np.empty_like(U)
    Un[1:-1] = U[1:-1] - dt / dx * (Fhat[1:] - Fhat[:-1])
    return _free_boundaries(Un, U)


SCHEMES = {
    "lf": lax_friedrichs,
    "lw": lax_wendroff,
    "hll": lambda U, g, dx, dt: godunov(U, g, dx, dt, "hll"),
    "hllc": lambda U, g, dx, dt: godunov(U, g, dx, dt, "hllc"),
}


def euler_solve(U: np.ndarray, gamma: float, dx: float, t_end: float,
                scheme: str = "hll", courant: float = 0.25,
                fixed_dt: float | None = None):
    """Advance to t_end, recomputing the step from the CFL condition each cycle.

    Returns (U, steps). With fixed_dt the step is never adapted - which is how you
    make a scheme go unstable on purpose.
    """
    step = SCHEMES[scheme]
    U = U.copy()
    t, n = 0.0, 0
    while t < t_end:
        dt = fixed_dt if fixed_dt is not None else cfl_timestep(U, gamma, dx, courant)
        dt = min(dt, t_end - t)
        U = step(U, gamma, dx, dt)
        t += dt
        n += 1
        if not np.all(np.isfinite(U)):
            break
    return U, n


# --------------------------------------------------------------------------------------
# Exact Riemann solver (Toro ch. 4): Newton iteration on the star pressure, then sampling.

def _f_K(p: float, rho: float, p_k: float, a: float, gamma: float):
    """Pressure function for one side and its derivative. Shock if p > p_k, else fan."""
    if p > p_k:
        A = 2.0 / ((gamma + 1.0) * rho)
        B = (gamma - 1.0) / (gamma + 1.0) * p_k
        root = np.sqrt(A / (p + B))
        return (p - p_k) * root, root * (1.0 - 0.5 * (p - p_k) / (p + B))
    power = (gamma - 1.0) / (2.0 * gamma)
    return (2.0 * a / (gamma - 1.0) * ((p / p_k) ** power - 1.0),
            (p / p_k) ** (-(gamma + 1.0) / (2.0 * gamma)) / (rho * a))


def star_pressure(left, right, gamma: float, tol: float = 1e-12) -> tuple[float, float]:
    """(p*, u*) in the region between the two nonlinear waves."""
    rl, ul, pl = left
    rr, ur, pr = right
    al, ar = np.sqrt(gamma * pl / rl), np.sqrt(gamma * pr / rr)
    p = max(0.5 * (pl + pr), 1e-12)
    for _ in range(100):
        fl, dfl = _f_K(p, rl, pl, al, gamma)
        fr, dfr = _f_K(p, rr, pr, ar, gamma)
        dp = (fl + fr + ur - ul) / (dfl + dfr)
        p_new = max(p - dp, 1e-12)
        if abs(p_new - p) < tol * max(p_new, 1.0):
            p = p_new
            break
        p = p_new
    fl, _ = _f_K(p, rl, pl, al, gamma)
    fr, _ = _f_K(p, rr, pr, ar, gamma)
    return p, 0.5 * (ul + ur) + 0.5 * (fr - fl)


def _sample_side(xi, rho, u, p, a, ps, us, gamma, sign):
    """Sample one side of the fan. sign=-1 for the left state, +1 for the right."""
    g1 = gamma - 1.0
    if ps > p:                                    # shock
        s = u + sign * a * np.sqrt((gamma + 1.0) / (2 * gamma) * ps / p + g1 / (2 * gamma))
        if sign * xi > sign * s:
            return rho, u, p
        ratio = ps / p
        r = rho * (ratio + g1 / (gamma + 1.0)) / (g1 / (gamma + 1.0) * ratio + 1.0)
        return r, us, ps
    a_star = a * (ps / p) ** (g1 / (2 * gamma))   # rarefaction
    if sign * xi > sign * (u + sign * a):
        return rho, u, p
    if sign * xi < sign * (us + sign * a_star):
        return rho * (ps / p) ** (1.0 / gamma), us, ps
    af = 2.0 / (gamma + 1.0) * (a - sign * g1 / 2.0 * (u - xi))
    uf = 2.0 / (gamma + 1.0) * (-sign * a + g1 / 2.0 * u + xi)
    return (rho * (af / a) ** (2.0 / g1), uf, p * (af / a) ** (2.0 * gamma / g1))


def exact_riemann(left, right, gamma: float, xi):
    """Exact (rho, u, p) of a Riemann problem at self-similar coordinate xi = (x - x0)/t.

    left, right are (rho, u, p). This is the reference solution the schemes are scored
    against: it has no mesh, so any disagreement is the scheme's fault.
    """
    ps, us = star_pressure(left, right, gamma)
    al = np.sqrt(gamma * left[2] / left[0])
    ar = np.sqrt(gamma * right[2] / right[0])
    out = np.empty((np.size(xi), 3))
    for k, s in enumerate(np.atleast_1d(xi)):
        if s <= us:
            out[k] = _sample_side(s, *left, al, ps, us, gamma, -1)
        else:
            out[k] = _sample_side(s, *right, ar, ps, us, gamma, +1)
    return out[:, 0], out[:, 1], out[:, 2]


def exact_solution(name: str, x: np.ndarray, t: float, gamma: float = 1.4):
    """Exact (rho, u, e, p) of a named Riemann problem on the grid x at time t."""
    rl, ul, pl, rr, ur, pr, xi, _ = RIEMANN[name]
    rho, u, p = exact_riemann((rl, ul, pl), (rr, ur, pr), gamma, (x - xi) / t)
    return rho, u, p / rho / (gamma - 1.0), p
