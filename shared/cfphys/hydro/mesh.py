"""Meshes: a general polygonal mesh with explicit connectivity, plus quality measures.

Two representations live side by side on purpose:

- A **logical** (structured) mesh is a pair of (nx+1, ny+1) coordinate arrays. Neighbours
  are index arithmetic; nothing else is stored.
- A **PolyMesh** (unstructured) stores node coordinates and, per cell, the list of its
  nodes. Everything else - edges, which cells touch an edge, which cells touch a node -
  has to be built and held in memory.

`from_logical` turns the first into the second so the cost of generality is measurable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PolyMesh:
    """An unstructured mesh of arbitrary polygons. Cell nodes are counter-clockwise."""

    nodes: np.ndarray                     # (n_nodes, 2)
    cells: list[np.ndarray]               # per cell, node indices
    _edges: np.ndarray | None = field(default=None, repr=False)
    _edge_cells: np.ndarray | None = field(default=None, repr=False)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_cells(self) -> int:
        return len(self.cells)

    @property
    def edges(self) -> np.ndarray:
        """(n_edges, 2) node pairs, each interior edge stored once."""
        if self._edges is None:
            self._build_edges()
        return self._edges

    @property
    def edge_cells(self) -> np.ndarray:
        """(n_edges, 2) cell indices either side of each edge; -1 means boundary."""
        if self._edge_cells is None:
            self._build_edges()
        return self._edge_cells

    def _build_edges(self) -> None:
        """The connectivity a structured mesh never needs: a dict keyed by node pair."""
        table: dict[tuple[int, int], list[int]] = {}
        for c, nodes in enumerate(self.cells):
            for k in range(len(nodes)):
                a, b = int(nodes[k]), int(nodes[(k + 1) % len(nodes)])
                table.setdefault((min(a, b), max(a, b)), []).append(c)
        keys = sorted(table)
        self._edges = np.array(keys, dtype=int).reshape(-1, 2)
        self._edge_cells = np.array(
            [(t[0], t[1] if len(t) > 1 else -1) for t in (table[k] for k in keys)],
            dtype=int).reshape(-1, 2)

    def cells_of_node(self) -> list[list[int]]:
        """Inverse map: for each node, the cells that use it."""
        out: list[list[int]] = [[] for _ in range(self.n_nodes)]
        for c, nodes in enumerate(self.cells):
            for n in nodes:
                out[int(n)].append(c)
        return out

    def neighbours(self, cell: int) -> list[int]:
        """Cells sharing an edge with `cell`. On a structured mesh this is i+-1, j+-1."""
        out = []
        for (a, b) in self.edge_cells:
            if a == cell and b >= 0:
                out.append(int(b))
            elif b == cell:
                out.append(int(a))
        return out

    def memory_bytes(self) -> int:
        """Bytes needed for coordinates plus all stored connectivity."""
        total = self.nodes.nbytes + sum(c.nbytes for c in self.cells)
        if self._edges is not None:
            total += self._edges.nbytes + self._edge_cells.nbytes
        return total


def polygon_area(poly: np.ndarray) -> float:
    """Signed area by the shoelace formula. Negative means the nodes wind clockwise."""
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygon_centroid(poly: np.ndarray) -> np.ndarray:
    """Area centroid of a simple polygon. Falls back to the node mean at zero area."""
    x, y = poly[:, 0], poly[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    a = 0.5 * float(np.sum(cross))
    if abs(a) < 1e-14:
        return poly.mean(axis=0)
    cx = float(np.sum((x + np.roll(x, -1)) * cross)) / (6.0 * a)
    cy = float(np.sum((y + np.roll(y, -1)) * cross)) / (6.0 * a)
    return np.array([cx, cy])


def cell_volumes(mesh: PolyMesh) -> np.ndarray:
    """Signed area of every cell. A negative entry is an inverted (tangled) cell."""
    return np.array([polygon_area(mesh.nodes[c]) for c in mesh.cells])


def cell_centroids(mesh: PolyMesh) -> np.ndarray:
    return np.array([polygon_centroid(mesh.nodes[c]) for c in mesh.cells])


def from_logical(x: np.ndarray, y: np.ndarray) -> PolyMesh:
    """Build a PolyMesh of quadrilaterals from logical (ni, nj) node coordinates."""
    ni, nj = x.shape
    nodes = np.stack([x.ravel(), y.ravel()], axis=1)
    idx = np.arange(ni * nj).reshape(ni, nj)
    cells = [np.array([idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]])
             for i in range(ni - 1) for j in range(nj - 1)]
    return PolyMesh(nodes=nodes, cells=cells)


# --------------------------------------------------------------------------------------
# Mesh quality. The condition number is the measure Kucharik's rezoner minimises:
# for one corner it is (|e1|^2 + |e2|^2) / V_tri, which blows up as the corner degenerates.

def triangle_condition(e1: np.ndarray, e2: np.ndarray, eps: float = 1e-12) -> float:
    vt = max(0.5 * (e1[1] * e2[0] - e1[0] * e2[1]), eps)
    return float((e1 @ e1 + e2 @ e2) / vt)


def cell_condition(poly: np.ndarray) -> float:
    """Sum of the corner condition numbers. 4 x 4 = 16 for a perfect square... see below.

    For a unit square each corner gives (1 + 1)/0.5 = 4, so the sum is 16 and the mean
    over corners is 4. That is the floor: any distortion raises it.
    """
    n = len(poly)
    total = 0.0
    for k in range(n):
        prev, cur, nxt = poly[(k - 1) % n], poly[k], poly[(k + 1) % n]
        total += triangle_condition(prev - cur, nxt - cur)
    return total


def cell_conditions(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean corner condition number of every cell of a logical mesh, shape (ni-1, nj-1).

    4.0 is a perfect square. A reflex (non-convex) corner has negative triangle area, is
    clamped to eps, and so returns a number of order 1e9 - the measure refuses to rank
    one tangled cell against another, which is the point: it only has to push them out.
    """
    ni, nj = x.shape
    out = np.empty((ni - 1, nj - 1))
    for i in range(ni - 1):
        for j in range(nj - 1):
            poly = np.array([[x[i, j], y[i, j]], [x[i + 1, j], y[i + 1, j]],
                             [x[i + 1, j + 1], y[i + 1, j + 1]], [x[i, j + 1], y[i, j + 1]]])
            out[i, j] = cell_condition(poly) / 4.0
    return out


def mesh_condition(x: np.ndarray, y: np.ndarray) -> float:
    """Mean corner condition number over a logical mesh. 4 is perfect, larger is worse."""
    return float(np.mean(cell_conditions(x, y)))


def aspect_ratios(mesh: PolyMesh) -> np.ndarray:
    """Longest edge over shortest edge per cell. 1 is isotropic."""
    out = []
    for c in mesh.cells:
        p = mesh.nodes[c]
        lengths = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        out.append(lengths.max() / lengths.min())
    return np.array(out)


# --------------------------------------------------------------------------------------
# Logical mesh generators, ported from refs/PF2/rezone.m. Each returns (x, y) of shape
# (ni, nj) holding node coordinates; ni = nx cells + 1 in the usual reading.

def grid_uniform(ni: int, nj: int, x1: float = 1.0, y1: float = 1.0):
    return np.meshgrid(np.linspace(0.0, x1, ni), np.linspace(0.0, y1, nj), indexing="ij")


def grid_random(ni: int, nj: int, amp: float = 0.3, seed: int = 0):
    """Interior nodes jittered by up to `amp` of a cell. Boundaries stay put."""
    rng = np.random.default_rng(seed)
    x, y = grid_uniform(ni, nj)
    dx, dy = 1.0 / (ni - 1), 1.0 / (nj - 1)
    rx = amp * (2.0 * rng.random((ni, nj)) - 1.0) * dx
    ry = amp * (2.0 * rng.random((ni, nj)) - 1.0) * dy
    rx[[0, -1], :] = 0.0
    ry[:, [0, -1]] = 0.0
    return x + rx, y + ry


def grid_tangled(ni: int, nj: int, seed: int = 0):
    """Interior nodes thrown anywhere in the domain. Produces inverted cells."""
    rng = np.random.default_rng(seed)
    x, y = grid_random(ni, nj, seed=seed)
    x[1:-1, 1:-1] = rng.random((ni - 2, nj - 2))
    y[1:-1, 1:-1] = rng.random((ni - 2, nj - 2))
    return x, y


def grid_salzmann(ni: int, nj: int, y1: float = 0.1):
    """Salzmann's skewed mesh: a shear that grows towards the bottom boundary."""
    x, y = grid_uniform(ni, nj, 1.0, y1)
    dx = 1.0 / (ni - 1)
    i = np.arange(ni)[:, None]
    j = np.arange(nj)[None, :]
    return x + (nj - 1 - j) * np.sin(np.pi * i / (ni - 1)) * dx, y


def grid_ring(ni: int, nj: int, r0: float = 0.5, r1: float = 1.0):
    """A half annulus: smooth but strongly non-orthogonal in Cartesian terms."""
    r = np.linspace(r0, r1, ni)[:, None]
    phi = np.linspace(0.0, np.pi, nj)[None, :]
    return r * np.cos(phi), r * np.sin(phi)


def grid_arrowhead(ni: int, nj: int, y1: float = 0.2, shift: float = 0.8):
    """A thin strip bent into a chevron. Cells stay valid but badly skewed."""
    x, y = grid_uniform(ni, nj, 1.0, y1)
    xc = 0.5
    return x, y + shift * (xc - np.abs(xc - x)) / xc


def grid_kershaw(ni: int, nj: int):
    """Kershaw's Z-mesh: the standard hard case, with ni = nj = 2k + 1 nodes."""
    ih = (ni - 1) // 2
    if 2 * ih != ni - 1 or ni != nj:
        raise ValueError("Kershaw mesh needs ni == nj == 2k + 1")
    xkl, xkr = 0.225, 0.775
    y = np.repeat(np.linspace(0.0, 1.0, nj)[None, :], ni, axis=0)
    x = np.zeros((ni, nj))
    cuts = [(ni - 1) / 48.0 * f for f in (9.0, 16.0, 33.0, 40.0)]
    # (x at the start, x at the end) of the kink line in each of the five bands
    for j in range(nj):
        jj = j
        if jj <= cuts[0]:
            xka = xkr
        elif jj <= cuts[1]:
            xka = _lerp_kink(xkr, cuts[0], xkl, cuts[1], jj, nj)
        elif jj <= cuts[2]:
            xka = _lerp_kink(xkl, cuts[1], xkr, cuts[2], jj, nj)
        elif jj <= cuts[3]:
            xka = _lerp_kink(xkr, cuts[2], xkl, cuts[3], jj, nj)
        else:
            xka = xkl
        dxl, dxr = xka / ih, (1.0 - xka) / ih
        i = np.arange(ni)
        x[:, j] = np.where(i <= ih, i * dxl, xka + (i - ih) * dxr)
    return x, y


def _lerp_kink(xb: float, jb: float, xe: float, je: float, j: float, nj: int) -> float:
    """Linear interpolation of the kink abscissa between two band boundaries."""
    yb, ye, yy = jb / (nj - 1), je / (nj - 1), j / (nj - 1)
    return xb + (xe - xb) / (ye - yb) * (yy - yb)
