"""ALE: rezoning the mesh, reconstructing a field, and remapping it conservatively.

Arbitrary Lagrangian-Eulerian = run a Lagrangian step, notice the mesh is deforming,
move the nodes somewhere better (rezone), then transfer every quantity from the old mesh
to the new one (remap). The remap is the delicate part: it must conserve mass exactly,
must not create new extrema, and must not smear the solution each time it runs - and it
runs every single cycle.

Ported from refs/PF2/{remap,reconstruct,rezone}.m.
"""

from __future__ import annotations

import numpy as np

# Test fields used to score a remap, from refs/PF2/reconstruct.m.
TEST_FUNCTIONS = {
    "linear": lambda x: 1.0 + 2.0 * x,
    "jump": lambda x: np.where(np.asarray(x) <= 0.58, 1.0, 2.0),
    "sine": lambda x: 2.0 + np.sin(2.0 * np.pi * np.asarray(x)),
}


def cell_averages(fn, xn: np.ndarray, nsamp: int = 101) -> np.ndarray:
    """Average a function over each cell. Sampling, not point evaluation: a cell average
    of a discontinuous field is not the value at the centre, and starting from the wrong
    thing makes every later error measurement meaningless."""
    s = np.linspace(0.0, 1.0, nsamp)
    xs = xn[:-1, None] + s[None, :] * np.diff(xn)[:, None]
    return np.mean(fn(xs), axis=1)


# --------------------------------------------------------------------------------------
# Reconstruction: recover a slope in each cell from the cell averages around it.

def reconstruct_slopes(xc: np.ndarray, gc: np.ndarray, method: str = "diff",
                       stencil: int = 1) -> np.ndarray:
    """Per-cell slope. 'const' is piecewise constant (first order), 'diff' a central
    difference, 'ls' a least-squares fit over a wider patch."""
    n = len(gc)
    sc = np.zeros(n)
    if method == "const":
        return sc
    if method == "diff":
        sc[1:-1] = (gc[2:] - gc[:-2]) / (xc[2:] - xc[:-2])
        sc[0], sc[-1] = sc[1], sc[-2]
        return sc
    if method == "ls":
        for i in range(n):
            lo, hi = max(i - stencil, 0), min(i + stencil, n - 1)
            dx = np.delete(xc[lo:hi + 1] - xc[i], i - lo)
            dg = np.delete(gc[lo:hi + 1] - gc[i], i - lo)
            sc[i] = np.sum(dg * dx) / np.sum(dx ** 2)
        return sc
    raise ValueError(f"unknown reconstruction {method!r}")


def barth_jespersen(xn: np.ndarray, xc: np.ndarray, gc: np.ndarray,
                    sc: np.ndarray) -> np.ndarray:
    """Scale each slope down until the reconstruction stays inside the neighbourhood's
    own min/max at every node. Unlimited reconstruction creates new extrema; after a few
    hundred remap cycles that is how a positive density goes negative."""
    n = len(gc)
    out = sc.copy()
    for i in range(1, n - 1):
        g_min = np.min(gc[i - 1:i + 2])
        g_max = np.max(gc[i - 1:i + 2])
        psi = 1.0
        for xnode in (xn[i], xn[i + 1]):
            d = gc[i] + sc[i] * (xnode - xc[i]) - gc[i]
            if d > 0.0:
                psi = min(psi, min(1.0, (g_max - gc[i]) / d))
            elif d < 0.0:
                psi = min(psi, min(1.0, (g_min - gc[i]) / d))
        out[i] = psi * sc[i]
    out[0] = out[-1] = 0.0
    return out


def eval_reconstruction(xc: np.ndarray, gc: np.ndarray, sc: np.ndarray,
                        i: int, x) -> np.ndarray:
    """The linear reconstruction of cell i, evaluated anywhere."""
    return gc[i] + sc[i] * (np.asarray(x) - xc[i])


# --------------------------------------------------------------------------------------
# Remap. Both variants integrate the same reconstruction; they differ in over what.

def _moments(xl: float, xr: float) -> tuple[float, float]:
    """Integrals of 1 and of x over [xl, xr]."""
    return xr - xl, 0.5 * (xr ** 2 - xl ** 2)


def _mass_over(xl: float, xr: float, xc, gc, sc, i: int) -> float:
    """Integral of cell i's reconstruction over [xl, xr], signed."""
    I1, Ix = _moments(xl, xr)
    return (gc[i] - xc[i] * sc[i]) * I1 + sc[i] * Ix


def remap_intersection(xn: np.ndarray, xc: np.ndarray, gc: np.ndarray, sc: np.ndarray,
                       xn_new: np.ndarray, patch: int = 1) -> np.ndarray:
    """Exact integration over the geometric overlap of each new cell with the old ones.

    Robust and the expensive one: in 2D the overlap of two polygons has to be clipped.
    `patch` limits the search to +-patch old cells, which is what production codes do -
    and is only correct while the mesh moves less than that. See notebook 19 S7.
    """
    n = len(gc)
    mc_new = np.zeros(n)
    for i in range(n):
        for ii in range(max(i - patch, 0), min(i + patch, n - 1) + 1):
            xl = max(xn_new[i], xn[ii])
            xr = min(xn_new[i + 1], xn[ii + 1])
            if xl < xr:
                mc_new[i] += _mass_over(xl, xr, xc, gc, sc, ii)
    return mc_new


def remap_swept(xn: np.ndarray, xc: np.ndarray, gc: np.ndarray, sc: np.ndarray,
                xn_new: np.ndarray) -> np.ndarray:
    """Integrate over the region each face sweeps as it moves, and treat it as a flux.

    Cheap - in 2D the swept region is one quadrilateral per face, no clipping - and
    conservative by construction, since the same swept mass leaves one cell and enters
    its neighbour. It is only *accurate* while a face sweeps less than one cell, because
    the donor is chosen from a single neighbour.
    """
    n = len(gc)
    vc = np.diff(xn)
    mc_new = np.empty(n)
    for i in range(n):
        fl = fr = 0.0
        I1, _ = _moments(xn[i], xn_new[i])
        donor = i if I1 > 0.0 else i - 1
        if 0 <= donor < n:
            fl = _mass_over(xn[i], xn_new[i], xc, gc, sc, donor)
        I1, _ = _moments(xn[i + 1], xn_new[i + 1])
        donor = i + 1 if I1 > 0.0 else i
        if 0 <= donor < n:
            fr = _mass_over(xn[i + 1], xn_new[i + 1], xc, gc, sc, donor)
        mc_new[i] = vc[i] * gc[i] + fr - fl
    return mc_new


def remap_1d(xn: np.ndarray, gc: np.ndarray, xn_new: np.ndarray,
             method: str = "intersection", recon: str = "diff",
             limit: bool = True, patch: int = 1) -> np.ndarray:
    """Transfer cell averages from mesh xn to mesh xn_new. Returns the new averages."""
    xc = 0.5 * (xn[:-1] + xn[1:])
    sc = reconstruct_slopes(xc, gc, recon)
    if limit:
        sc = barth_jespersen(xn, xc, gc, sc)
    if method == "intersection":
        mc_new = remap_intersection(xn, xc, gc, sc, xn_new, patch)
    elif method == "swept":
        mc_new = remap_swept(xn, xc, gc, sc, xn_new)
    else:
        raise ValueError(f"unknown remap {method!r}")
    return mc_new / np.diff(xn_new)


def remap_errors(xn: np.ndarray, gc: np.ndarray, fn) -> dict[str, float]:
    """Relative L1, L2 and Linf error against a reference field, plus total mass."""
    vc = np.diff(xn)
    ref = cell_averages(fn, xn)
    d = np.abs(gc - ref)
    return {"L1": float(np.sum(d * vc) / np.sum(np.abs(ref) * vc)),
            "L2": float(np.sqrt(np.sum(d ** 2 * vc) / np.sum(ref ** 2 * vc))),
            "Linf": float(np.max(d) / np.max(np.abs(ref))),
            "mass": float(np.sum(gc * vc))}


# --------------------------------------------------------------------------------------
# Rezoning: where to put the nodes.

def rezone_tensor(xn: np.ndarray, phase: float) -> np.ndarray:
    """Cyclic compress/relax motion x -> x(1-d) + x^3 d, d = 0.5 sin(2 pi phase).

    The mesh squeezes towards one end and comes back, returning to uniform at
    phase = 0, 0.5, 1 - so after a whole cycle the mesh is the one it started on and any
    error left in the field is purely the remap's fault.
    """
    d = 0.5 * np.sin(2.0 * np.pi * phase)
    xi = np.linspace(xn[0], xn[-1], len(xn))
    out = xi * (1.0 - d) + xi ** 3 * d
    out[0], out[-1] = xn[0], xn[-1]
    return out


def rezone_laplace_1d(xn: np.ndarray) -> np.ndarray:
    """One pass of (x[i-1] + 2 x[i] + x[i+1]) / 4 on the interior nodes."""
    out = xn.copy()
    out[1:-1] = 0.25 * (xn[:-2] + 2.0 * xn[1:-1] + xn[2:])
    return out


def rezone_laplace_2d(x: np.ndarray, y: np.ndarray, w=(4.0, 2.0, 1.0)):
    """Weighted average of a node with its 8 neighbours. Cheap and effective on a mesh
    that is already near-Cartesian; on a strongly skewed one it averages across logical
    directions that are not perpendicular and can push nodes past each other."""
    w0, w1, w2 = w
    norm = w0 + 4 * w1 + 4 * w2
    out = []
    for a in (x, y):
        r = a.copy()
        r[1:-1, 1:-1] = (w0 * a[1:-1, 1:-1]
                         + w1 * (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
                         + w2 * (a[:-2, :-2] + a[2:, :-2] + a[2:, 2:] + a[:-2, 2:])) / norm
        out.append(r)
    return out[0], out[1]


def rezone_winslow_2d(x: np.ndarray, y: np.ndarray):
    """Winslow's elliptic smoother: one Jacobi sweep of the inverted Laplace equations.

    The metric coefficients alpha, beta, gamma weight the smoothing by the mesh's own
    logical directions rather than by x and y, which costs about twice the arithmetic of
    the Laplace average and buys robustness on skewed meshes - see notebook 19 S7.
    """
    xr, yr = x.copy(), y.copy()
    xxi = 0.5 * (x[2:, 1:-1] - x[:-2, 1:-1])
    xet = 0.5 * (x[1:-1, 2:] - x[1:-1, :-2])
    yxi = 0.5 * (y[2:, 1:-1] - y[:-2, 1:-1])
    yet = 0.5 * (y[1:-1, 2:] - y[1:-1, :-2])
    al = xxi ** 2 + yxi ** 2
    be = xxi * xet + yxi * yet
    ga = xet ** 2 + yet ** 2
    for a, r in ((x, xr), (y, yr)):
        cross = a[2:, 2:] - a[:-2, 2:] + a[:-2, :-2] - a[2:, :-2]
        r[1:-1, 1:-1] = 0.5 / (al + ga) * (al * (a[1:-1, 2:] + a[1:-1, :-2])
                                           + ga * (a[2:, 1:-1] + a[:-2, 1:-1])
                                           - 0.5 * be * cross)
    return xr, yr


def orthogonality(x: np.ndarray, y: np.ndarray) -> float:
    """Mean |cos| of the angle between the two logical mesh directions. 0 is orthogonal."""
    ex = np.stack([x[2:, 1:-1] - x[:-2, 1:-1], y[2:, 1:-1] - y[:-2, 1:-1]], axis=-1)
    ey = np.stack([x[1:-1, 2:] - x[1:-1, :-2], y[1:-1, 2:] - y[1:-1, :-2]], axis=-1)
    cos = np.sum(ex * ey, axis=-1) / (np.linalg.norm(ex, axis=-1) * np.linalg.norm(ey, axis=-1))
    return float(np.mean(np.abs(cos)))
