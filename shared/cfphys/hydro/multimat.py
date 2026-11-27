"""Multi-material cells: volume fractions in, interface geometry out.

A cell that straddles a material interface has no single density or pressure. The fix is
to store a volume fraction alpha per material per cell, plus enough geometry to put the
interface back. Nothing in alpha says *where* the interface is - reconstruction has to
guess it from the neighbours, and the methods differ only in what they guess from:

- SLIC / onion skin:  the normal is forced onto a coordinate axis.
- Youngs VOF / PLIC:  the normal is minus the gradient of alpha.
- MOF:                also stores the material centroid, and fits the normal to it.

All three reproduce alpha exactly, by construction. They differ purely in accuracy.
"""

from __future__ import annotations

import numpy as np

from .mesh import polygon_area, polygon_centroid

UNIT_SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def clip_halfplane(poly: np.ndarray, normal: np.ndarray, d: float) -> np.ndarray:
    """Sutherland-Hodgman clip of a convex polygon to the halfplane n . x <= d."""
    n = np.asarray(normal, dtype=float)
    out: list[np.ndarray] = []
    m = len(poly)
    for k in range(m):
        a, b = poly[k], poly[(k + 1) % m]
        fa, fb = n @ a - d, n @ b - d
        if fa <= 0.0:
            out.append(a)
        if fa * fb < 0.0:                                        # edge crosses the line
            out.append(a + (b - a) * fa / (fa - fb))
    return np.array(out) if out else np.empty((0, 2))


def clipped_fraction(poly: np.ndarray, normal: np.ndarray, d: float) -> float:
    """Area fraction of `poly` on the n . x <= d side."""
    piece = clip_halfplane(poly, normal, d)
    if len(piece) < 3:
        return 0.0
    return abs(polygon_area(piece)) / abs(polygon_area(poly))


def find_offset(poly: np.ndarray, normal: np.ndarray, alpha: float,
                iters: int = 60) -> float:
    """The d that makes the clipped fraction equal alpha. Bisection: the fraction is a
    monotone function of d, so there is nothing cleverer to do and no way to fail."""
    proj = poly @ np.asarray(normal, dtype=float)
    lo, hi = float(proj.min()), float(proj.max())
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if clipped_fraction(poly, normal, mid) < alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def interface_segment(poly: np.ndarray, normal: np.ndarray, alpha: float):
    """The interface line inside one cell, as the two points where it crosses the cell.

    Returns None for a pure cell (alpha at 0 or 1), where there is no interface.
    """
    if alpha <= 1e-12 or alpha >= 1.0 - 1e-12:
        return None
    d = find_offset(poly, normal, alpha)
    piece = clip_halfplane(poly, normal, d)
    if len(piece) < 3:
        return None
    on = np.abs(piece @ np.asarray(normal, float) - d) < 1e-9 * max(1.0, abs(d))
    pts = piece[on]
    return (pts[0], pts[-1]) if len(pts) >= 2 else None


# --------------------------------------------------------------------------------------
# Where the normal comes from.

def _bilinear(poly: np.ndarray, sx: np.ndarray, sy: np.ndarray):
    """Map the unit square onto a quadrilateral; used to subsample any cell."""
    px = ((1 - sx) * (1 - sy) * poly[0, 0] + sx * (1 - sy) * poly[1, 0]
          + sx * sy * poly[2, 0] + (1 - sx) * sy * poly[3, 0])
    py = ((1 - sx) * (1 - sy) * poly[0, 1] + sx * (1 - sy) * poly[1, 1]
          + sx * sy * poly[2, 1] + (1 - sx) * sy * poly[3, 1])
    return px, py


def sample_fractions(inside, x: np.ndarray, y: np.ndarray, nsub: int = 40) -> np.ndarray:
    """Volume fractions of the region `inside(x, y)` on a logical mesh, by subsampling.

    Uniform subsampling converges as O(1/nsub) for a curved boundary, so nsub=40 gives
    fractions good to a few 1e-3 - well below the reconstruction errors being compared.
    """
    ni, nj = x.shape
    s = (np.arange(nsub) + 0.5) / nsub
    sx, sy = np.meshgrid(s, s, indexing="ij")
    out = np.empty((ni - 1, nj - 1))
    for i in range(ni - 1):
        for j in range(nj - 1):
            # bilinear map of the unit square onto the quad
            p = np.array([[x[i, j], y[i, j]], [x[i + 1, j], y[i + 1, j]],
                          [x[i + 1, j + 1], y[i + 1, j + 1]], [x[i, j + 1], y[i, j + 1]]])
            px, py = _bilinear(p, sx, sy)
            out[i, j] = np.mean(inside(px, py))
    return out


def youngs_normals(alpha: np.ndarray, dx: float = 1.0, dy: float = 1.0) -> np.ndarray:
    """Youngs' normal: minus the gradient of alpha, by central differences.

    alpha falls from 1 inside the material to 0 outside, so -grad(alpha) points out of
    the material. Shape (ni, nj, 2). Edge cells use one-sided differences.
    """
    ga = np.gradient(alpha, dx, dy, edge_order=1)
    nrm = -np.stack([ga[0], ga[1]], axis=-1)
    mag = np.linalg.norm(nrm, axis=-1, keepdims=True)
    return np.where(mag > 1e-14, nrm / np.where(mag > 1e-14, mag, 1.0), np.array([1.0, 0.0]))


def slic_normals(alpha: np.ndarray, dx: float = 1.0, dy: float = 1.0) -> np.ndarray:
    """SLIC: take Youngs' normal, then snap it to whichever axis dominates.

    This is the onion-skin reconstruction: the interface inside every cell is a straight
    line parallel to a mesh line, so a diagonal interface comes back as a staircase.
    """
    n = youngs_normals(alpha, dx, dy)
    keep = np.abs(n[..., 0]) >= np.abs(n[..., 1])
    out = np.zeros_like(n)
    out[..., 0] = np.where(keep, np.sign(n[..., 0]), 0.0)
    out[..., 1] = np.where(keep, 0.0, np.sign(n[..., 1]))
    out[np.all(out == 0.0, axis=-1)] = np.array([1.0, 0.0])
    return out


def mof_normal(poly: np.ndarray, alpha: float, centroid_ref: np.ndarray,
               n_scan: int = 72, refine: int = 40):
    """Moment-of-Fluid normal: the angle whose reconstruction best matches the stored
    material centroid. Needs no neighbours at all - the extra moment replaces them.

    Coarse angular scan then golden-section refinement, since the centroid defect is
    smooth in the angle but not convex.
    """
    def defect(theta: float) -> float:
        nrm = np.array([np.cos(theta), np.sin(theta)])
        d = find_offset(poly, nrm, alpha, iters=40)
        piece = clip_halfplane(poly, nrm, d)
        if len(piece) < 3:
            return np.inf
        return float(np.linalg.norm(polygon_centroid(piece) - centroid_ref))

    thetas = np.linspace(0.0, 2.0 * np.pi, n_scan, endpoint=False)
    vals = [defect(t) for t in thetas]
    k = int(np.argmin(vals))
    lo, hi = thetas[k] - 2 * np.pi / n_scan, thetas[k] + 2 * np.pi / n_scan
    phi = 0.5 * (np.sqrt(5.0) - 1.0)
    a, b = hi - phi * (hi - lo), lo + phi * (hi - lo)
    fa, fb = defect(a), defect(b)
    for _ in range(refine):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - phi * (hi - lo)
            fa = defect(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + phi * (hi - lo)
            fb = defect(b)
    t = 0.5 * (lo + hi)
    return np.array([np.cos(t), np.sin(t)])


def sample_centroids(inside, x: np.ndarray, y: np.ndarray, nsub: int = 40):
    """Material centroid inside each cell, alongside the fractions. MOF's extra input."""
    ni, nj = x.shape
    s = (np.arange(nsub) + 0.5) / nsub
    sx, sy = np.meshgrid(s, s, indexing="ij")
    cent = np.full((ni - 1, nj - 1, 2), np.nan)
    for i in range(ni - 1):
        for j in range(nj - 1):
            p = np.array([[x[i, j], y[i, j]], [x[i + 1, j], y[i + 1, j]],
                          [x[i + 1, j + 1], y[i + 1, j + 1]], [x[i, j + 1], y[i, j + 1]]])
            px, py = _bilinear(p, sx, sy)
            m = inside(px, py)
            if m.any():
                cent[i, j] = [px[m].mean(), py[m].mean()]
    return cent


def cell_polygon(x: np.ndarray, y: np.ndarray, i: int, j: int) -> np.ndarray:
    """The quadrilateral of logical cell (i, j), counter-clockwise."""
    return np.array([[x[i, j], y[i, j]], [x[i + 1, j], y[i + 1, j]],
                     [x[i + 1, j + 1], y[i + 1, j + 1]], [x[i, j + 1], y[i, j + 1]]])


def reconstruct_interface(alpha: np.ndarray, x: np.ndarray, y: np.ndarray,
                          normals: np.ndarray):
    """Interface segments for every mixed cell. Returns a list of (p0, p1) pairs."""
    segs = []
    for i in range(alpha.shape[0]):
        for j in range(alpha.shape[1]):
            seg = interface_segment(cell_polygon(x, y, i, j), normals[i, j], alpha[i, j])
            if seg is not None:
                segs.append(seg)
    return segs


def interface_length(segs) -> float:
    """Total length of the reconstructed interface: compare against the exact perimeter."""
    return float(sum(np.linalg.norm(b - a) for a, b in segs))


def material_polygons(alpha: np.ndarray, x: np.ndarray, y: np.ndarray,
                      normals: np.ndarray):
    """The reconstructed material polygon of every cell that holds any of it."""
    out = []
    for i in range(alpha.shape[0]):
        for j in range(alpha.shape[1]):
            a = alpha[i, j]
            poly = cell_polygon(x, y, i, j)
            if a >= 1.0 - 1e-12:
                out.append(poly)
            elif a > 1e-12:
                d = find_offset(poly, normals[i, j], a)
                piece = clip_halfplane(poly, normals[i, j], d)
                if len(piece) >= 3:
                    out.append(piece)
    return out


def symmetric_difference(alpha: np.ndarray, x, y, normals, inside, nsub: int = 60):
    """Area where the reconstruction and the true region disagree, by subsampling.

    This is the honest score: interface length can come out right by accident, but the
    symmetric difference only shrinks if the material is actually in the right place.
    """
    ni, nj = alpha.shape
    s = (np.arange(nsub) + 0.5) / nsub
    sx, sy = np.meshgrid(s, s, indexing="ij")
    total = 0.0
    for i in range(ni):
        for j in range(nj):
            poly = cell_polygon(x, y, i, j)
            px, py = _bilinear(poly, sx, sy)
            truth = inside(px, py)
            a = alpha[i, j]
            if a >= 1.0 - 1e-12:
                rec = np.ones_like(truth, dtype=bool)
            elif a <= 1e-12:
                rec = np.zeros_like(truth, dtype=bool)
            else:
                nrm = normals[i, j]
                rec = (nrm[0] * px + nrm[1] * py) <= find_offset(poly, nrm, a)
            total += float(np.mean(truth != rec)) * abs(polygon_area(poly))
    return total
