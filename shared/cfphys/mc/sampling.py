"""Random number generation, sampling from distributions, and Monte Carlo integration."""

from __future__ import annotations

from typing import Callable

import numpy as np


def lcg(n: int, seed: int = 1, a: int = 65539, c: int = 0, m: int = 2 ** 31):
    """A linear congruential generator: x <- (a x + c) mod m, returned on [0, 1).

    The defaults are IBM's RANDU, kept deliberately because it is famously broken -
    see notebook 08. Modern code should use np.random.default_rng (PCG64).
    """
    x = seed
    out = np.empty(n)
    for i in range(n):
        x = (a * x + c) % m
        out[i] = x / m
    return out


def inversion_exponential(u, rate: float = 1.0):
    """Exponential samples from uniforms by inverting the CDF.

    F(x) = 1 - exp(-rate x)  =>  x = -ln(1 - u) / rate.
    Exact and rejection-free, but it needs an invertible CDF.
    """
    return -np.log1p(-np.asarray(u)) / rate


def rejection_sample(pdf: Callable, n: int, lo: float, hi: float, ceiling: float,
                     rng: np.random.Generator | None = None):
    """Sample from `pdf` on [lo, hi] by rejection under a flat envelope.

    Returns (samples, acceptance_rate). Works for any pdf you can evaluate, even an
    unnormalised one - but the efficiency is the ratio of the area under the pdf to the
    area of the box, so a loose ceiling is expensive.
    """
    rng = np.random.default_rng() if rng is None else rng
    kept, n_kept, n_tried = [], 0, 0
    while n_kept < n:
        batch = max(n, 1000)
        x = rng.uniform(lo, hi, batch)
        y = rng.uniform(0.0, ceiling, batch)
        accepted = x[y < pdf(x)]
        kept.append(accepted)
        n_kept += accepted.size
        n_tried += batch
    return np.concatenate(kept)[:n], n_kept / n_tried


def mc_integrate(f: Callable, lo, hi, n: int, rng: np.random.Generator | None = None):
    """Plain Monte Carlo estimate of the integral of f over a box, with its error bar.

    Returns (estimate, standard_error). The error falls as 1/sqrt(n) regardless of
    dimension - which is the whole reason the method exists.
    """
    rng = np.random.default_rng() if rng is None else rng
    lo, hi = np.atleast_1d(lo).astype(float), np.atleast_1d(hi).astype(float)
    dim = lo.size
    x = rng.uniform(lo, hi, size=(n, dim))
    values = f(x if dim > 1 else x[:, 0])
    volume = float(np.prod(hi - lo))
    return volume * values.mean(), volume * values.std(ddof=1) / np.sqrt(n)


def importance_integrate(f: Callable, sampler: Callable, pdf: Callable, n: int,
                         rng: np.random.Generator | None = None):
    """Monte Carlo with samples drawn from `pdf` instead of uniformly.

    Estimates int f dx as the mean of f(x)/p(x) over x ~ p. Choosing p close in shape to
    |f| collapses the variance; choosing it badly - especially with thinner tails than f -
    makes things worse, and can make the variance infinite.
    """
    rng = np.random.default_rng() if rng is None else rng
    x = sampler(n, rng)
    w = f(x) / pdf(x)
    return w.mean(), w.std(ddof=1) / np.sqrt(n)
