"""Bayesian optimisation: choose where to measure next, when measuring is expensive.

The setting is a black box. You cannot differentiate it, you have no idea of its shape,
and each evaluation costs a laser shot, a wind-tunnel hour or a day of simulation. Twenty
evaluations is the budget - so the GA of notebook 24, which happily spends 10,000, is out.

The idea: fit a Gaussian process to what you have measured (notebook 25), which gives a
mean *and* an uncertainty everywhere, then let an **acquisition function** turn that pair
into a single score and evaluate wherever the score is highest. The acquisition function
is cheap to optimise because it is built from the surrogate, not the real objective.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from .kriging import as_points, gp_posterior, log_marginal_likelihood


def probability_of_improvement(mean, sd, best: float, xi: float = 0.0):
    """P(f(x) < f_best): the chance this point is an improvement at all.

    Ignores *how much* of an improvement, so it favours points where the mean is already
    just below the best and the variance is tiny - exploitation over exploration.
    """
    sd = np.maximum(sd, 1e-12)
    return norm.cdf((best - xi - mean) / sd)


def expected_improvement(mean, sd, best: float, xi: float = 0.0):
    """E[max(f_best - f(x), 0)]: the improvement, weighted by its probability.

        EI = (f_best - mu - xi) Phi(Z) + sigma phi(Z),   Z = (f_best - mu - xi)/sigma

    The two terms are the trade-off made explicit: the first rewards a low mean, the second
    rewards a large variance. It needs no tuning to be sensible, which is why it is the
    default in practice.
    """
    sd = np.maximum(sd, 1e-12)
    z = (best - xi - mean) / sd
    return (best - xi - mean) * norm.cdf(z) + sd * norm.pdf(z)


def lower_confidence_bound(mean, sd, best: float, kappa: float = 2.0):
    """mu - kappa sigma, negated so that larger is better like the others.

    Purely optimistic: it goes wherever the plausible best value is lowest. kappa is an
    explicit exploration dial, which is both its strength and its weakness.
    """
    return -(mean - kappa * np.maximum(sd, 0.0))


ACQUISITIONS = {"pi": probability_of_improvement,
                "ei": expected_improvement,
                "lcb": lower_confidence_bound}


@dataclass
class BOResult:
    x: np.ndarray
    fun: float
    X: np.ndarray
    y: np.ndarray
    n_eval: int
    history: dict = field(default_factory=dict)


def _candidate_grid(bounds, n: int, rng):
    """Where the acquisition function is maximised. A dense random set is enough, because
    the surrogate is cheap and the acquisition surface does not need to be resolved
    exactly - only its argmax, approximately."""
    lo, hi = np.asarray(bounds, dtype=float).T
    return rng.uniform(lo, hi, size=(n, len(lo)))


def bayes_optimise(objective, bounds, n_init: int = 5, n_iter: int = 20,
                   acquisition: str = "ei", kappa: float = 2.0, xi: float = 0.0,
                   length_scale: float | None = None, variance: float = 1.0,
                   noise: float = 1e-6, n_candidates: int = 2000, seed: int = 0,
                   tune_every: int = 0):
    """Minimise an expensive objective in `n_init + n_iter` evaluations.

    With `tune_every > 0` the GP's length scale is re-selected by maximising the log
    marginal likelihood (notebook 25 S8) every that-many iterations, rather than being
    fixed - which notebook 26 S7 shows matters a great deal.
    """
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(bounds, dtype=float).T
    d = len(lo)
    acq_fn = ACQUISITIONS[acquisition]
    extra = {"kappa": kappa} if acquisition == "lcb" else {"xi": xi}
    ell = length_scale if length_scale is not None else 0.2 * float(np.mean(hi - lo))

    X = rng.uniform(lo, hi, size=(n_init, d))
    y = np.asarray(objective(X), dtype=float).ravel()
    history = {"n_eval": [], "best": [], "chosen": [], "length_scale": []}

    for it in range(n_iter):
        y_mean, y_std = y.mean(), max(y.std(), 1e-12)
        y_scaled = (y - y_mean) / y_std          # the GP has unit prior variance

        if tune_every and it % tune_every == 0 and len(y) > 3:
            grid = np.geomspace(0.02, 2.0, 25) * float(np.mean(hi - lo))
            ell = float(grid[int(np.argmax([
                log_marginal_likelihood(X, y_scaled, length_scale=g, variance=variance,
                                        noise=noise) for g in grid]))])

        cand = _candidate_grid(bounds, n_candidates, rng)
        mu, var = gp_posterior(X, y_scaled, cand, length_scale=ell, variance=variance,
                               noise=noise)
        score = acq_fn(mu, np.sqrt(var), y_scaled.min(), **extra)
        x_next = cand[int(np.argmax(score))]

        X = np.vstack([X, x_next])
        y = np.append(y, float(np.asarray(objective(x_next[None, :])).ravel()[0]))
        history["n_eval"].append(len(y))
        history["best"].append(float(y.min()))
        history["chosen"].append(x_next.copy())
        history["length_scale"].append(ell)

    best = int(np.argmin(y))
    return BOResult(x=X[best].copy(), fun=float(y[best]), X=X, y=y, n_eval=len(y),
                    history=history)


def random_search(objective, bounds, n_eval: int = 25, seed: int = 0):
    """The baseline any optimiser has to beat, and often does not."""
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(bounds, dtype=float).T
    X = rng.uniform(lo, hi, size=(n_eval, len(lo)))
    y = np.asarray(objective(X), dtype=float).ravel()
    best = int(np.argmin(y))
    return BOResult(x=X[best].copy(), fun=float(y[best]), X=X, y=y, n_eval=n_eval,
                    history={"n_eval": list(range(1, n_eval + 1)),
                             "best": list(np.minimum.accumulate(y))})


def surrogate_surface(result: BOResult, bounds, grid_points: int = 200,
                      length_scale: float | None = None, variance: float = 1.0,
                      noise: float = 1e-6, acquisition: str = "ei", **extra):
    """The GP mean, sd and acquisition score on a grid - for plotting a 1D run."""
    lo, hi = np.asarray(bounds, dtype=float).T
    xs = np.linspace(lo[0], hi[0], grid_points).reshape(-1, 1)
    y_mean, y_std = result.y.mean(), max(result.y.std(), 1e-12)
    y_scaled = (result.y - y_mean) / y_std
    ell = length_scale if length_scale is not None else 0.2 * float(hi[0] - lo[0])
    mu, var = gp_posterior(result.X, y_scaled, xs, length_scale=ell, variance=variance,
                           noise=noise)
    sd = np.sqrt(var)
    score = ACQUISITIONS[acquisition](mu, sd, y_scaled.min(), **extra)
    return xs.ravel(), mu * y_std + y_mean, sd * y_std, score
