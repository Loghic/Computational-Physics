"""Iterated maps: orbits, bifurcation diagrams, Lyapunov exponents, Shannon entropy."""

from __future__ import annotations

from typing import Callable

import numpy as np


def logistic(x, r):
    """The logistic map x -> r x (1 - x)."""
    return r * x * (1.0 - x)


def logistic_prime(x, r):
    """Its derivative, needed for the Lyapunov exponent."""
    return r * (1.0 - 2.0 * x)


def orbit(f: Callable, x0: float, n: int, r, discard: int = 0) -> np.ndarray:
    """Iterate x <- f(x, r) n times from x0, dropping the first `discard` points."""
    x = x0
    out = np.empty(n)
    for i in range(discard):
        x = f(x, r)
    for i in range(n):
        x = f(x, r)
        out[i] = x
    return out


def bifurcation(r_values, n_keep: int = 200, n_discard: int = 600,
                x0: float = 0.4, f: Callable = logistic):
    """Points of the attractor for each r. Returns (r_repeated, x) ready to scatter.

    Every r is iterated from the same x0; `n_discard` iterations are thrown away so what
    remains is the attractor rather than the approach to it.
    """
    r_values = np.asarray(r_values, dtype=float)
    x = np.full(r_values.shape, x0)
    for _ in range(n_discard):
        x = f(x, r_values)
    xs = np.empty((n_keep, r_values.size))
    for i in range(n_keep):
        x = f(x, r_values)
        xs[i] = x
    return np.repeat(r_values, n_keep), xs.T.ravel()


def lyapunov(r, n: int = 20000, discard: int = 1000, x0: float = 0.4,
             f: Callable = logistic, fprime: Callable = logistic_prime):
    """Largest Lyapunov exponent, lambda = <ln |f'(x)|> along the orbit.

    Positive means nearby trajectories separate exponentially - chaos. Negative means they
    merge onto a periodic attractor. Zero marks a bifurcation.

    ponytail: averages ln|f'| directly, which is fine for a 1D map; for flows you need
    Gram-Schmidt reorthonormalisation of a tangent basis instead.
    """
    r = np.asarray(r, dtype=float)
    x = np.full(r.shape, x0, dtype=float)
    for _ in range(discard):
        x = f(x, r)
    total = np.zeros(r.shape)
    for _ in range(n):
        x = f(x, r)
        total += np.log(np.abs(fprime(x, r)) + 1e-300)   # guard the exact-zero derivative
    return total / n


def shannon_entropy(samples, bins: int = 64, value_range=(0.0, 1.0)) -> float:
    """Shannon entropy in nats of a sampled distribution, from a histogram.

    Measures how much of the available state space the orbit actually visits: 0 for a
    fixed point, ln(bins) for something that fills the interval uniformly.
    """
    counts, _ = np.histogram(samples, bins=bins, range=value_range)
    p = counts[counts > 0] / counts.sum()
    return float(-np.sum(p * np.log(p)))
