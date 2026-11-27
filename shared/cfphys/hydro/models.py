"""Physics closures a hydrodynamics code needs before it describes anything real.

The Euler equations of notebook 16 are three equations in four unknowns, and they contain
no dissipation and no energy source. Three closures fill those gaps:

- an **equation of state** p = P(rho, e), which closes the system,
- **heat conduction**, a parabolic term with a strongly nonlinear coefficient,
- **laser absorption**, the energy source that drives a laser-plasma simulation.

Formulae follow refs/PF2/main.pdf, slides 37-43.
"""

from __future__ import annotations

import numpy as np
import scipy.constants as sc
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# --------------------------------------------------------------------------------------
# Equations of state.

def eos_ideal(rho, e, gamma: float = 1.4):
    """p = (gamma - 1) rho e. Fine for a hot, dilute corona; useless for a cold solid,
    where it predicts zero pressure at zero internal energy however compressed."""
    return (gamma - 1.0) * np.asarray(rho) * np.asarray(e)


def eos_stiffened(rho, e, gamma: float = 4.4, p_inf: float = 6.0e8):
    """Stiffened gas: p = (gamma - 1) rho e - gamma p_inf.

    The constant p_inf stands in for the cohesive forces an ideal gas has none of, so the
    material resists compression at zero temperature. The defaults are the usual water
    fit (gamma = 4.4, p_inf = 6e8 Pa).
    """
    return (gamma - 1.0) * np.asarray(rho) * np.asarray(e) - gamma * p_inf


def sound_speed_ideal(rho, p, gamma: float = 1.4):
    return np.sqrt(gamma * np.asarray(p) / np.asarray(rho))


def sound_speed_stiffened(rho, p, gamma: float = 4.4, p_inf: float = 6.0e8):
    """c^2 = gamma (p + p_inf) / rho, which is (gamma-1) gamma (rho e - p_inf) / rho.

    Negative below rho e = p_inf: the state is in tension and the EOS has left its range
    of validity. Clamped to zero rather than returning nan.
    """
    return np.sqrt(np.maximum(gamma * (np.asarray(p) + p_inf) / np.asarray(rho), 0.0))


def temperature_ideal(e, gamma: float = 1.4, mu: float = 1.0):
    """T from specific internal energy for an ideal gas of mean mass mu (in u)."""
    cv = sc.k / (mu * sc.m_u * (gamma - 1.0))
    return np.asarray(e) / cv


# --------------------------------------------------------------------------------------
# Heat conduction.

def spitzer_harm(T, Z: float = 1.0, ln_lambda: float = 10.0):
    """Classical Spitzer-Harm electron conductivity, T in kelvin, result in W/(m K).

        kappa = 20 (2/pi)^{3/2} (4 pi eps0)^2 k^{7/2} T^{5/2} / (sqrt(m_e) e^4 Z lnL) d_ee

    with the electron-electron correction d_ee = 0.095 (Z + 0.24)/(1 + 0.24 Z).

    The (4 pi eps0)^2 is **not** in the form printed on the slide, which is Gaussian: in
    Gaussian units e^2 has dimensions of energy x length and no eps0 appears. Dropping it
    in SI overestimates kappa by 1/(4 pi eps0)^2 ~ 8e19. See notebook 21 S2.

    The T^{5/2} is what matters numerically: a factor 2 in temperature is a factor 5.66
    in conductivity, which is why the conduction solve has to be nonlinear.
    """
    d_ee = 0.095 * (Z + 0.24) / (1.0 + 0.24 * Z)
    pref = (20.0 * (2.0 / np.pi) ** 1.5 * (4.0 * np.pi * sc.epsilon_0) ** 2
            * sc.k ** 3.5 / (np.sqrt(sc.m_e) * sc.e ** 4))
    return pref * np.asarray(T, dtype=float) ** 2.5 / (Z * ln_lambda) * d_ee


def free_streaming_limit(T, rho, mu: float = 1.0, f: float = 0.1):
    """Largest heat flux electrons can physically carry: q = f n_e k T v_th.

    Spitzer-Harm is a diffusive approximation and assumes a small mean free path. At a
    steep laser-driven gradient it returns a flux larger than free-streaming electrons
    could deliver, which is unphysical. f is a fudge factor, in practice 0.05 to 0.3.
    """
    T = np.asarray(T, dtype=float)
    n_e = np.asarray(rho, dtype=float) / (mu * sc.m_u)
    v_th = np.sqrt(sc.k * T / sc.m_e)
    return f * n_e * sc.k * T * v_th


def limit_conductivity(kappa, T, dx: float, q_max):
    """Scale kappa down wherever -kappa grad T exceeds q_max. Returns the scaled kappa."""
    grad = np.gradient(np.asarray(T, dtype=float), dx)
    flux = np.abs(np.asarray(kappa, dtype=float) * grad)
    scale = np.ones_like(flux)
    hot = flux > q_max
    np.divide(q_max, flux, out=scale, where=hot)
    return kappa * scale


FACE_AVERAGES = {
    "arithmetic": lambda kl, kr: 0.5 * (kl + kr),
    "harmonic": lambda kl, kr: 2.0 * kl * kr / np.maximum(kl + kr, 1e-300),
    "upwind": lambda kl, kr: np.maximum(kl, kr),
}


def conduction_step(T: np.ndarray, kappa_fn, dx: float, dt: float,
                    rho_cv=1.0, picard: int = 20, tol: float = 1e-10,
                    bc: str = "insulated", face: str = "arithmetic") -> np.ndarray:
    """One implicit step of rho cv T_t = (kappa(T) T_x)_x, Picard-linearised.

    Implicit because kappa ~ T^{5/2} makes the explicit stability limit
    dt < dx^2 rho cv / (2 kappa) collapse exactly where the physics is interesting.

    `face` chooses how the cell conductivities are averaged onto a face. It looks like a
    detail and is not: the harmonic mean is correct for resistances in series, but it is
    dominated by the *smaller* value, so across a nonlinear front - where kappa drops by
    many orders - it closes the face and the wave stops moving. Notebook 21 S7 measures
    that.
    """
    n = len(T)
    rho_cv = np.broadcast_to(np.asarray(rho_cv, dtype=float), (n,))
    T_new = T.copy()
    for _ in range(picard):
        k = np.asarray(kappa_fn(T_new), dtype=float)
        k = np.broadcast_to(k, (n,))
        kf = FACE_AVERAGES[face](k[:-1], k[1:])                          # faces
        lam = dt / (rho_cv * dx ** 2)
        lower = np.zeros(n)
        upper = np.zeros(n)
        diag = np.ones(n)
        lower[:-1] = -lam[1:] * kf
        upper[1:] = -lam[:-1] * kf
        diag[1:-1] = 1.0 + lam[1:-1] * (kf[:-1] + kf[1:])
        if bc == "insulated":
            diag[0] = 1.0 + lam[0] * kf[0]
            diag[-1] = 1.0 + lam[-1] * kf[-1]
        elif bc == "dirichlet":
            diag[0] = diag[-1] = 1.0
            upper[1] = lower[-2] = 0.0
        else:
            raise ValueError(f"unknown bc {bc!r}")
        A = sp.diags([lower[:-1], diag, upper[1:]], [-1, 0, 1], format="csc")
        rhs = T.copy()
        prev = T_new
        T_new = spla.spsolve(A, rhs)
        if np.max(np.abs(T_new - prev)) < tol * max(1.0, np.max(np.abs(T_new))):
            break
    return T_new


def conduction_solve(T: np.ndarray, kappa_fn, dx: float, dt: float, steps: int,
                     **kw) -> np.ndarray:
    for _ in range(steps):
        T = conduction_step(T, kappa_fn, dx, dt, **kw)
    return T


def front_position(x: np.ndarray, T: np.ndarray, level: float) -> float:
    """Where T last crosses `level`, by linear interpolation. The nonlinear heat wave has
    a genuinely sharp edge, so this is a well-defined number, unlike for linear diffusion."""
    above = np.flatnonzero(T >= level)
    if len(above) == 0 or above[-1] + 1 >= len(x):
        return float("nan")
    i = above[-1]
    w = (T[i] - level) / (T[i] - T[i + 1])
    return float(x[i] + w * (x[i + 1] - x[i]))


# --------------------------------------------------------------------------------------
# Laser absorption.

def critical_density(wavelength: float, mu: float = 1.0, Z: float = 1.0) -> float:
    """Mass density at which the plasma frequency equals the laser frequency.

    Above it the light cannot propagate and is reflected; n_c = eps0 m_e omega^2 / e^2.
    """
    omega = 2.0 * np.pi * sc.c / wavelength
    n_c = sc.epsilon_0 * sc.m_e * omega ** 2 / sc.e ** 2
    return n_c * mu * sc.m_u / Z


def deposit_critical(rho: np.ndarray, intensity: float, rho_crit: float,
                     dx: float, ca: float = 1.0) -> np.ndarray:
    """All the absorbed energy into the single cell at the critical surface.

    The laser is taken to arrive from the low-index end. Simple, needs one free
    coefficient, and dumps the entire beam into one cell - which is where Kucharik's
    "series of cell explosions" comes from.
    """
    power = np.zeros_like(rho)
    over = np.flatnonzero(rho >= rho_crit)
    if len(over):
        power[over[0]] = ca * intensity / dx
    return power


def inverse_bremsstrahlung(rho: np.ndarray, T: np.ndarray, rho_crit: float,
                           coeff: float = 1.0) -> np.ndarray:
    """Absorption coefficient along the ray, in the collisional (IB) approximation:

        kappa_IB ~ coeff * (rho/rho_c)^2 / (T^{3/2} sqrt(1 - rho/rho_c))

    It diverges at the critical surface and vanishes in the corona, so most of the beam
    is absorbed in a layer just below critical rather than in one cell.
    """
    r = np.clip(np.asarray(rho, dtype=float) / rho_crit, 0.0, 1.0 - 1e-6)
    return coeff * r ** 2 / (np.asarray(T, dtype=float) ** 1.5 * np.sqrt(1.0 - r))


def deposit_bremsstrahlung(rho: np.ndarray, T: np.ndarray, intensity: float,
                           rho_crit: float, dx: float, coeff: float = 1.0):
    """March the beam in, absorbing exp(-kappa dx) per cell. Returns (power, reflected).

    Whatever reaches the critical surface is dumped there, so the two models differ only
    in how much of the beam survives the corona - not in total energy.
    """
    k = inverse_bremsstrahlung(rho, T, rho_crit, coeff)
    power = np.zeros_like(rho, dtype=float)
    I = float(intensity)
    for i in range(len(rho)):
        if rho[i] >= rho_crit:
            power[i] += I / dx
            return power, 0.0
        absorbed = I * (1.0 - np.exp(-k[i] * dx))
        power[i] = absorbed / dx
        I -= absorbed
    return power, I
