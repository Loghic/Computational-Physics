"""Markov chain Monte Carlo: the Metropolis algorithm and the chains behind it."""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..md.lj import minimum_image


def metropolis(log_target: Callable, x0, n: int, step: float,
               rng: np.random.Generator | None = None, burn_in: int = 0):
    """Sample from exp(log_target(x)) by a random-walk Metropolis chain.

    Returns (samples, acceptance_fraction). Only differences of log_target are ever used,
    so the target may be unnormalised - which is the whole reason the method exists.
    """
    rng = np.random.default_rng() if rng is None else rng
    x = np.asarray(x0, dtype=float)
    logp = log_target(x)
    out = np.empty((n,) + x.shape)
    accepted = 0
    for i in range(n + burn_in):
        trial = x + rng.normal(0.0, step, size=x.shape)
        logp_trial = log_target(trial)
        if np.log(rng.random()) < logp_trial - logp:      # always accept if uphill
            x, logp = trial, logp_trial
            accepted += 1
        if i >= burn_in:
            out[i - burn_in] = x
    return out, accepted / (n + burn_in)


def stationary_distribution(transition: np.ndarray) -> np.ndarray:
    """The stationary distribution of a row-stochastic transition matrix.

    The left eigenvector of T with eigenvalue 1, normalised to sum to one. Exists and is
    unique when the chain is irreducible and aperiodic - the two halves of ergodicity.
    """
    values, vectors = np.linalg.eig(transition.T)
    idx = int(np.argmin(np.abs(values - 1.0)))
    pi = np.real(vectors[:, idx])
    return pi / pi.sum()


def lj_energy(pos: np.ndarray, box: float, rcut: float = 2.5) -> float:
    """Total Lennard-Jones energy, shifted at the cutoff. Matches cfphys.md.lj_forces."""
    dr = minimum_image(pos[:, None, :] - pos[None, :, :], box)
    r2 = np.einsum("ijk,ijk->ij", dr, dr)
    np.fill_diagonal(r2, np.inf)
    inside = (r2 < rcut * rcut) & (r2 > 0.0)
    inv6 = np.zeros_like(r2)
    np.divide(1.0, r2 ** 3, out=inv6, where=inside)
    c6 = rcut ** -6.0
    u = np.where(inside, 4.0 * inv6 * (inv6 - 1.0) - 4.0 * c6 * (c6 - 1.0), 0.0)
    return 0.5 * float(u.sum())


def lj_energy_one(pos: np.ndarray, i: int, xi: np.ndarray, box: float,
                  rcut: float = 2.5) -> float:
    """Energy of particle i at position xi against every other particle.

    O(N) instead of O(N^2): the only term that changes when one particle moves.
    """
    dr = minimum_image(xi[None, :] - pos, box)
    r2 = np.einsum("ij,ij->i", dr, dr)
    r2[i] = np.inf
    inside = (r2 < rcut * rcut) & (r2 > 0.0)
    inv6 = np.zeros_like(r2)
    np.divide(1.0, r2 ** 3, out=inv6, where=inside)
    c6 = rcut ** -6.0
    return float(np.sum(np.where(inside, 4.0 * inv6 * (inv6 - 1.0) - 4.0 * c6 * (c6 - 1.0), 0.0)))


def lj_mc_sweep(pos: np.ndarray, box: float, beta: float, max_dr: float,
                rng: np.random.Generator, rcut: float = 2.5):
    """One sweep: N attempted single-particle displacements. Returns (pos, n_accepted).

    Each move costs O(N) because only particle i's interactions change - this is why
    Monte Carlo is cheaper per move than MD is per step.
    """
    n = len(pos)
    accepted = 0
    for i in rng.permutation(n):
        old = pos[i]
        trial = old + rng.uniform(-max_dr, max_dr, size=pos.shape[1])
        trial = trial % box                               # keep inside the periodic box
        delta = lj_energy_one(pos, i, trial, box, rcut) - lj_energy_one(pos, i, old, box, rcut)
        if delta <= 0.0 or rng.random() < np.exp(-beta * delta):
            pos[i] = trial
            accepted += 1
    return pos, accepted / n


def ising_sweep(spins: np.ndarray, beta: float, rng: np.random.Generator, field: float = 0.0):
    """One Metropolis sweep of the 2D Ising model on a periodic square lattice."""
    n = spins.shape[0]
    accepted = 0
    for _ in range(spins.size):
        i, j = rng.integers(n), rng.integers(n)
        neighbours = (spins[(i + 1) % n, j] + spins[(i - 1) % n, j]
                      + spins[i, (j + 1) % n] + spins[i, (j - 1) % n])
        delta = 2.0 * spins[i, j] * (neighbours + field)
        if delta <= 0.0 or rng.random() < np.exp(-beta * delta):
            spins[i, j] *= -1
            accepted += 1
    return spins, accepted / spins.size


def autocorrelation(series: np.ndarray, max_lag: int = 200) -> np.ndarray:
    """Normalised autocorrelation function of a time series."""
    x = np.asarray(series, dtype=float)
    x = x - x.mean()
    var = float(x @ x)
    if var == 0.0:
        return np.ones(max_lag)
    return np.array([float(x[: len(x) - k] @ x[k:]) / var for k in range(max_lag)])
