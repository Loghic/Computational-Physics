"""SINDy: recover the governing equation itself from a trajectory.

Given measurements x(t), build a library of candidate terms - polynomials, trigonometric
functions - evaluate each at every sample, and solve

    dx/dt = Theta(x) . xi

for the coefficients xi. The physical insight is that almost every xi is **zero**: real
governing equations have a handful of terms, not hundreds. So solve it with a sparsity
constraint and the surviving terms are the equation.

Unlike a neural network this returns something readable, which is the entire point.
"""

from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np


def polynomial_library(X: np.ndarray, degree: int = 3, include_bias: bool = True):
    """All monomials in the state variables up to `degree`. Returns (Theta, names)."""
    X = np.atleast_2d(X)
    n_samples, n_vars = X.shape
    cols, names = [], []
    if include_bias:
        cols.append(np.ones(n_samples))
        names.append("1")
    labels = [f"x{i}" for i in range(n_vars)] if n_vars > 1 else ["x"]
    for d in range(1, degree + 1):
        for combo in combinations_with_replacement(range(n_vars), d):
            cols.append(np.prod(X[:, combo], axis=1))
            counts = {i: combo.count(i) for i in set(combo)}
            names.append(" ".join(labels[i] + ("" if c == 1 else f"^{c}")
                                  for i, c in sorted(counts.items())))
    return np.stack(cols, axis=1), names


def finite_difference_derivative(X: np.ndarray, dt: float):
    """Central differences for dX/dt, dropping the two endpoints. Returns (dX, interior)."""
    X = np.atleast_2d(X)
    return (X[2:] - X[:-2]) / (2.0 * dt), slice(1, -1)


def stlsq(Theta: np.ndarray, dX: np.ndarray, threshold: float = 0.05,
          iterations: int = 20, alpha: float = 0.0):
    """Sequentially thresholded least squares: the original SINDy solver.

    Least-squares fit, zero every coefficient below `threshold`, refit on what is left,
    repeat. Not a convex relaxation and not guaranteed optimal - but it is two lines, it
    converges in a handful of passes, and it returns exact zeros rather than small numbers.
    """
    dX = np.atleast_2d(dX)
    if dX.shape[0] != Theta.shape[0]:
        dX = dX.T
    n_terms, n_targets = Theta.shape[1], dX.shape[1]
    xi = np.zeros((n_terms, n_targets))
    for j in range(n_targets):
        active = np.ones(n_terms, dtype=bool)
        for _ in range(iterations):
            if not active.any():
                break
            A = Theta[:, active]
            if alpha > 0.0:
                coef = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ dX[:, j])
            else:
                coef, *_ = np.linalg.lstsq(A, dX[:, j], rcond=None)
            small = np.abs(coef) < threshold
            if not small.any():
                xi[active, j] = coef
                break
            idx = np.flatnonzero(active)
            active[idx[small]] = False
            xi[:, j] = 0.0
            xi[idx[~small], j] = coef[~small]
    return xi


def format_equations(xi: np.ndarray, names, targets=None, precision: int = 3):
    """Print the recovered system the way a human would write it."""
    xi = np.atleast_2d(xi)
    targets = targets or [f"d{'xyz'[j] if xi.shape[1] <= 3 else f'x{j}'}/dt"
                          for j in range(xi.shape[1])]
    lines = []
    for j, target in enumerate(targets):
        terms = [f"{xi[i, j]:+.{precision}f} {names[i]}"
                 for i in range(len(names)) if xi[i, j] != 0.0]
        lines.append(f"{target} = " + (" ".join(terms) if terms else "0"))
    return lines


def sparsity(xi: np.ndarray) -> int:
    """How many terms survived. The whole point is that this is small."""
    return int(np.count_nonzero(xi))
