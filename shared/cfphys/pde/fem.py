"""1D finite elements for -u'' = f, Galerkin method with Lagrange elements."""

from __future__ import annotations

from typing import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# Gauss-Legendre points and weights on the reference element [-1, 1]
GAUSS = {
    1: (np.array([0.0]), np.array([2.0])),
    2: (np.array([-1, 1]) / np.sqrt(3.0), np.array([1.0, 1.0])),
    3: (np.array([-np.sqrt(3 / 5), 0.0, np.sqrt(3 / 5)]), np.array([5 / 9, 8 / 9, 5 / 9])),
    4: (np.array([-0.8611363115940526, -0.3399810435848563,
                  0.3399810435848563, 0.8611363115940526]),
        np.array([0.3478548451374538, 0.6521451548625461,
                  0.6521451548625461, 0.3478548451374538])),
}


def shape_functions(order: int, xi):
    """Lagrange shape functions and their xi-derivatives on the reference element."""
    xi = np.asarray(xi, dtype=float)
    if order == 1:
        n = np.stack([0.5 * (1 - xi), 0.5 * (1 + xi)])
        dn = np.stack([np.full_like(xi, -0.5), np.full_like(xi, 0.5)])
    elif order == 2:
        n = np.stack([0.5 * xi * (xi - 1), 1 - xi ** 2, 0.5 * xi * (xi + 1)])
        dn = np.stack([xi - 0.5, -2 * xi, xi + 0.5])
    else:
        raise ValueError("order must be 1 or 2")
    return n, dn


def hat(x, nodes: np.ndarray, i: int):
    """The piecewise-linear basis function that is 1 at node i and 0 at every other node."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    if i > 0:
        left = (x >= nodes[i - 1]) & (x <= nodes[i])
        out[left] = (x[left] - nodes[i - 1]) / (nodes[i] - nodes[i - 1])
    if i < len(nodes) - 1:
        # >= at the very first node, so the basis sums to 1 at the left endpoint too
        right = ((x >= nodes[i]) if i == 0 else (x > nodes[i])) & (x <= nodes[i + 1])
        out[right] = (nodes[i + 1] - x[right]) / (nodes[i + 1] - nodes[i])
    return out


def assemble_poisson(nodes: np.ndarray, source: Callable, order: int = 1,
                     n_quad: int = 3):
    """Assemble K u = b for -u'' = f with linear or quadratic Lagrange elements.

    Returns (K, b, dof_x) with K sparse. Element by element: map the reference element
    onto the physical one, evaluate the shape functions at the quadrature points, and
    scatter the small element matrices into the global one.
    """
    n_elem = len(nodes) - 1
    nodes_per_elem = order + 1
    n_dof = order * n_elem + 1
    dof_x = np.empty(n_dof)

    pts, wts = GAUSS[n_quad]
    rows, cols, vals = [], [], []
    b = np.zeros(n_dof)

    for e in range(n_elem):
        x_left, x_right = nodes[e], nodes[e + 1]
        h = x_right - x_left
        jac = 0.5 * h                                     # dx/dxi
        local = np.arange(order * e, order * e + nodes_per_elem)

        n_shape, dn_shape = shape_functions(order, pts)
        x_quad = x_left + 0.5 * h * (pts + 1.0)
        dof_x[local] = x_left + 0.5 * h * (np.linspace(-1, 1, nodes_per_elem) + 1.0)

        f_quad = np.asarray(source(x_quad), dtype=float)
        for a in range(nodes_per_elem):
            b[local[a]] += np.sum(wts * n_shape[a] * f_quad) * jac
            for c in range(nodes_per_elem):
                # integral of u' v' : the 1/jac^2 from two derivatives, times jac from dx
                k = np.sum(wts * dn_shape[a] * dn_shape[c]) / jac
                rows.append(local[a])
                cols.append(local[c])
                vals.append(k)

    k_mat = sp.coo_matrix((vals, (rows, cols)), shape=(n_dof, n_dof)).tocsr()
    return k_mat, b, dof_x


def solve_poisson_fem(nodes: np.ndarray, source: Callable, order: int = 1,
                      n_quad: int = 3, left: float = 0.0, right: float = 0.0):
    """Solve -u'' = f with Dirichlet values at both ends. Returns (dof_x, u)."""
    k_mat, b, dof_x = assemble_poisson(nodes, source, order, n_quad)
    n_dof = len(dof_x)
    interior = np.arange(1, n_dof - 1)

    b_int = b[interior] - k_mat[interior][:, [0]].toarray().ravel() * left \
        - k_mat[interior][:, [n_dof - 1]].toarray().ravel() * right
    u = np.empty(n_dof)
    u[0], u[-1] = left, right
    u[interior] = spla.spsolve(k_mat[interior][:, interior].tocsc(), b_int)
    return dof_x, u


def l2_error(dof_x: np.ndarray, u: np.ndarray, exact: Callable, order: int = 1,
             n_quad: int = 4) -> float:
    """L2 norm of the error, integrated element by element with Gauss quadrature."""
    pts, wts = GAUSS[n_quad]
    n_shape, _ = shape_functions(order, pts)
    n_elem = (len(dof_x) - 1) // order
    total = 0.0
    for e in range(n_elem):
        local = np.arange(order * e, order * e + order + 1)
        x_left, x_right = dof_x[local[0]], dof_x[local[-1]]
        jac = 0.5 * (x_right - x_left)
        x_quad = x_left + (x_right - x_left) * 0.5 * (pts + 1.0)
        u_h = np.einsum("a,aq->q", u[local], n_shape)
        total += np.sum(wts * (u_h - exact(x_quad)) ** 2) * jac
    return float(np.sqrt(total))
