"""Kriging and Gaussian processes: interpolation that knows how uncertain it is.

Both answer the same question - given measurements at scattered points, what is the value
elsewhere, and how confident are we? They are the same algorithm, developed twice:

- **Kriging** came from geostatistics (Krige 1951, formalised by Matheron in the 1960s)
  and expresses spatial structure through a **variogram**, gamma(h), the average
  dissimilarity of values a distance h apart.
- **Gaussian process regression** came from machine learning and expresses the same thing
  through a **kernel** k(x, x'), the covariance of values at two points.

They are related by gamma(h) = sigma^2 - C(h), and notebook 25 S7 verifies numerically
that they give identical predictions.

Unlike every interpolation scheme in notebooks 12-21, both return a **variance** alongside
the estimate, which is what makes the Bayesian optimisation of notebook 26 possible.
"""

from __future__ import annotations

import numpy as np


def as_points(X: np.ndarray) -> np.ndarray:
    """Coerce to shape (n_points, n_dims). A 1D array is n points in 1D, not one n-D point."""
    X = np.asarray(X, dtype=float)
    return X.reshape(-1, 1) if X.ndim == 1 else np.atleast_2d(X)


def pairwise_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Euclidean distances between every row of A and every row of B."""
    A = as_points(A)
    B = as_points(B)
    return np.sqrt(np.maximum(
        np.sum(A ** 2, 1)[:, None] + np.sum(B ** 2, 1)[None, :] - 2.0 * A @ B.T, 0.0))


# --------------------------------------------------------------------------------------
# Inverse distance weighting: the method kriging is usually compared against.

def idw(x_known: np.ndarray, y_known: np.ndarray, x_query: np.ndarray,
        power: float = 2.0, eps: float = 1e-12) -> np.ndarray:
    """Shepard's inverse distance weighting: w_i proportional to 1/d_i^p.

    The weights depend on **distance alone**. Two datasets with identical point positions
    get identical weights however differently their values are correlated - which is
    exactly the deficiency notebook 25 S5 measures.
    """
    d = pairwise_distances(x_query, x_known)
    w = 1.0 / np.maximum(d, eps) ** power
    exact = d < eps                                   # sitting on a sample point
    w = np.where(exact.any(axis=1, keepdims=True), exact.astype(float), w)
    return (w @ np.asarray(y_known).ravel()) / w.sum(axis=1)


# --------------------------------------------------------------------------------------
# Variograms.

def experimental_variogram(x: np.ndarray, y: np.ndarray, n_bins: int = 15,
                           max_lag: float | None = None):
    """Semivariogram gamma(h) = 0.5 * mean (y_i - y_j)^2 over pairs separated by ~h.

    Returns (lags, gamma, counts). It is computed from data and is typically noisy at
    large lag, where few pairs contribute - which is why a model has to be fitted to it.
    """
    x = as_points(x)
    y = np.asarray(y).ravel()
    d = pairwise_distances(x, x)
    iu = np.triu_indices(len(y), k=1)
    dist, diff = d[iu], 0.5 * (y[iu[0]] - y[iu[1]]) ** 2
    max_lag = max_lag if max_lag is not None else 0.5 * dist.max()
    edges = np.linspace(0.0, max_lag, n_bins + 1)
    idx = np.digitize(dist, edges) - 1
    lags, gammas, counts = [], [], []
    for b in range(n_bins):
        sel = idx == b
        if sel.sum() == 0:
            continue
        lags.append(dist[sel].mean())
        gammas.append(diff[sel].mean())
        counts.append(int(sel.sum()))
    return np.array(lags), np.array(gammas), np.array(counts)


def spherical(h, nugget: float, sill: float, rng_: float):
    """Reaches its sill exactly at h = range. The geostatistical default."""
    h = np.asarray(h, dtype=float)
    t = np.minimum(h / rng_, 1.0)
    # gamma(0) must be exactly 0; the nugget is the limit as h -> 0+, not the value at 0.
    return np.where(h > 0.0, nugget + (sill - nugget) * (1.5 * t - 0.5 * t ** 3), 0.0)


def exponential(h, nugget: float, sill: float, rng_: float):
    """Approaches the sill asymptotically; 95% of it at h = 3 * range."""
    h = np.asarray(h, dtype=float)
    return np.where(h > 0.0, nugget + (sill - nugget) * (1.0 - np.exp(-h / rng_)), 0.0)


def gaussian_model(h, nugget: float, sill: float, rng_: float):
    """Parabolic at the origin, so it implies a very smooth field."""
    h = np.asarray(h, dtype=float)
    return np.where(h > 0.0,
                    nugget + (sill - nugget) * (1.0 - np.exp(-(h / rng_) ** 2)), 0.0)


VARIOGRAMS = {"spherical": spherical, "exponential": exponential,
              "gaussian": gaussian_model}


def fit_variogram(lags: np.ndarray, gamma: np.ndarray, model: str = "spherical",
                  counts: np.ndarray | None = None):
    """Least-squares fit of (nugget, sill, range), weighted by pair count if given."""
    from scipy.optimize import curve_fit
    fn = VARIOGRAMS[model]
    p0 = [max(gamma.min(), 1e-9), gamma.max(), 0.3 * lags.max()]
    bounds = ([0.0, 1e-12, 1e-6], [gamma.max(), 10.0 * gamma.max(), 10.0 * lags.max()])
    sigma = 1.0 / np.sqrt(counts) if counts is not None else None
    popt, _ = curve_fit(fn, lags, gamma, p0=p0, bounds=bounds, sigma=sigma,
                        maxfev=20000)
    return dict(zip(("nugget", "sill", "range"), popt))


# --------------------------------------------------------------------------------------
# Ordinary kriging.

def ordinary_kriging(x_known: np.ndarray, y_known: np.ndarray, x_query: np.ndarray,
                     model: str = "spherical", nugget: float = 0.0, sill: float = 1.0,
                     range_: float = 1.0, return_weights: bool = False):
    """Ordinary kriging: the best linear unbiased estimator for the given variogram.

    Unbiasedness is imposed as the constraint sum(w) = 1, which enters the system as a
    Lagrange multiplier - hence the bordered matrix:

        [ gamma(x_i, x_j)   1 ] [ w   ]   [ gamma(x_i, x_0) ]
        [       1^T         0 ] [ mu  ] = [        1        ]

    Returns (prediction, variance), or (prediction, variance, weights).
    """
    xk, xq = as_points(x_known), as_points(x_query)
    yk = np.asarray(y_known).ravel()
    fn = VARIOGRAMS[model]
    n = len(yk)

    A = np.ones((n + 1, n + 1))
    A[:n, :n] = fn(pairwise_distances(xk, xk), nugget, sill, range_)
    A[n, n] = 0.0
    np.fill_diagonal(A[:n, :n], 0.0)

    B = np.ones((n + 1, len(xq)))
    B[:n] = fn(pairwise_distances(xk, xq), nugget, sill, range_)

    sol = np.linalg.solve(A, B)
    weights, mu = sol[:n], sol[n]
    pred = weights.T @ yk
    var = np.maximum(np.sum(weights * B[:n], axis=0) + mu, 0.0)
    return (pred, var, weights) if return_weights else (pred, var)


def simple_kriging(x_known: np.ndarray, y_known: np.ndarray, x_query: np.ndarray,
                   model: str = "gaussian", nugget: float = 0.0, sill: float = 1.0,
                   range_: float = 1.0, mean: float = 0.0):
    """Simple kriging: the mean is **known** and supplied, so there is no constraint.

        [ C(x_i, x_j) ] [ w ] = [ C(x_i, x_0) ],    estimate = mean + w . (y - mean)

    The distinction from `ordinary_kriging` matters and is easy to miss. Ordinary kriging
    treats the mean as unknown and estimates it, which is what the Lagrange multiplier and
    the sum(w) = 1 constraint are for. Simple kriging does not - and it is therefore the
    one that coincides *exactly* with a zero-mean Gaussian process. Notebook 25 S7 checks
    both correspondences.
    """
    xk, xq = as_points(x_known), as_points(x_query)
    yk = np.asarray(y_known).ravel() - mean
    fn = VARIOGRAMS[model]
    # covariance from the variogram: C(h) = sill - gamma(h)
    C = sill - fn(pairwise_distances(xk, xk), nugget, sill, range_)
    c0 = sill - fn(pairwise_distances(xk, xq), nugget, sill, range_)
    w = np.linalg.solve(C, c0)
    return mean + w.T @ yk, np.maximum(sill - np.sum(w * c0, axis=0), 0.0)


# --------------------------------------------------------------------------------------
# Gaussian process regression: the same thing, said in covariance language.

def rbf_kernel(A: np.ndarray, B: np.ndarray, length_scale: float = 1.0,
               variance: float = 1.0) -> np.ndarray:
    """k(x, x') = variance * exp(-|x - x'|^2 / (2 l^2)). The squared-exponential kernel.

    Related to the Gaussian variogram by gamma(h) = variance - k(h), with
    l = range / sqrt(2).
    """
    return variance * np.exp(-0.5 * pairwise_distances(A, B) ** 2 / length_scale ** 2)


def matern52(A: np.ndarray, B: np.ndarray, length_scale: float = 1.0,
             variance: float = 1.0) -> np.ndarray:
    """Matern 5/2: less smooth than RBF, and usually the better default in practice,
    because the RBF kernel assumes infinite differentiability that real data rarely has."""
    r = np.sqrt(5.0) * pairwise_distances(A, B) / length_scale
    return variance * (1.0 + r + r ** 2 / 3.0) * np.exp(-r)


KERNELS = {"rbf": rbf_kernel, "matern52": matern52}


def gp_posterior(X_train: np.ndarray, y_train: np.ndarray, X_query: np.ndarray,
                 kernel: str = "rbf", length_scale: float = 1.0, variance: float = 1.0,
                 noise: float = 1e-10):
    """Posterior mean and variance of a zero-mean GP, conditioned on the observations.

        mean = K_qt (K_tt + sigma^2 I)^-1 y
        cov  = K_qq - K_qt (K_tt + sigma^2 I)^-1 K_tq

    This is the **conditioning** step: a Gaussian conditioned on some of its components is
    again Gaussian, with these parameters. Everything GP regression does is that one fact.
    `noise` doubles as the nugget and as the jitter that keeps K_tt invertible.
    """
    k = KERNELS[kernel]
    Xt, Xq = as_points(X_train), as_points(X_query)
    y = np.asarray(y_train).ravel()

    K = k(Xt, Xt, length_scale, variance) + noise * np.eye(len(y))
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    Kq = k(Xt, Xq, length_scale, variance)
    mean = Kq.T @ alpha
    v = np.linalg.solve(L, Kq)
    var = np.maximum(np.diag(k(Xq, Xq, length_scale, variance)) - np.sum(v ** 2, axis=0),
                     0.0)
    return mean, var


def gp_prior_samples(X: np.ndarray, n_samples: int = 5, kernel: str = "rbf",
                     length_scale: float = 1.0, variance: float = 1.0, seed: int = 0):
    """Draw functions from the prior - what 'a distribution over functions' looks like."""
    X = as_points(X)
    K = KERNELS[kernel](X, X, length_scale, variance) + 1e-10 * np.eye(len(X))
    L = np.linalg.cholesky(K)
    return (L @ np.random.default_rng(seed).normal(size=(len(X), n_samples))).T


def log_marginal_likelihood(X_train: np.ndarray, y_train: np.ndarray,
                            kernel: str = "rbf", length_scale: float = 1.0,
                            variance: float = 1.0, noise: float = 1e-6) -> float:
    """log p(y | hyperparameters). Maximising it is how a GP picks its own length scale,
    and it automatically balances fit against complexity - no validation set needed."""
    Xt = as_points(X_train)
    y = np.asarray(y_train).ravel()
    K = KERNELS[kernel](Xt, Xt, length_scale, variance) + noise * np.eye(len(y))
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    return float(-0.5 * y @ alpha - np.sum(np.log(np.diag(L)))
                 - 0.5 * len(y) * np.log(2.0 * np.pi))
