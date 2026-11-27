# %% [markdown]
# # 17 — Unstructured meshes
#
# **What this is for.** Every notebook so far has used `np.linspace`. The mesh was a
# spacing `dx`, neighbours were `j-1` and `j+1`, and none of it needed storing. That works
# because every domain so far has been a line or a rectangle.
#
# Real problems are not rectangles, and once the mesh moves with the fluid (`18`) it stops
# being anything you can write down. This notebook is about what replaces `dx`: an explicit
# data structure holding where the nodes are, which nodes make a cell, and which cells
# touch which. The method content is small — geometry on polygons, and measures of how
# distorted a cell is — but it is the vocabulary notebooks `18`–`21` are written in, and the
# costs it introduces decide the design of a hydrocode.
#
# The honest summary, before the detail: **generality is not free, and the price is mostly
# memory and indirection rather than arithmetic.**
#
# **Read before:** `13_fvm` §2 (finite volumes need only cell volumes and face fluxes, which
# is what makes them portable to any mesh), `04_compiled_vs_interpreted` §5 (why pointer
# chasing costs what it does).
# **Next:** `18_lagrangian_hydro` puts hydrodynamics on a mesh that moves.

# %%
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from scipy.spatial import Voronoi

from cfphys.hydro import (PolyMesh, aspect_ratios, cell_centroids, cell_condition,
                          cell_conditions, cell_volumes, from_logical, grid_arrowhead,
                          grid_kershaw, grid_random, grid_ring, grid_salzmann,
                          grid_tangled, grid_uniform, mesh_condition, polygon_area,
                          polygon_centroid)
from cfphys.util import use_style

use_style()

# %% [markdown]
# ## 2. Theory
#
# ### Structured and unstructured
#
# | | structured (grid) | unstructured (mesh) |
# |---|---|---|
# | Node numbering | a simple enumeration $(i,j)$ | arbitrary |
# | Connectivity | **implicit** — index arithmetic | **stored**, explicitly |
# | Cell shape | all the same; usually rectangles | any polygon or polyhedron |
# | Domain | only simple ones | any shape |
# | Generation | trivial, inside your own code | hard; specialised software |
# | Memory | just coordinates | coordinates **plus all connectivity** |
# | Neighbour access | very fast | a search, unless tabulated |
#
# The rule of thumb from Kuchařík's slides: *complex domain ⇒ unstructured; otherwise
# structured.* There is no virtue in generality you are not using.
#
# ("Mesh" and "grid" are usually synonyms. Some authors reserve grid for structured and
# mesh for unstructured; this collection does not, and says which it means.)
#
# ### What has to be stored
#
# A structured mesh needs two arrays of coordinates. An unstructured mesh needs, at
# minimum, node coordinates and the node list of each cell — and in practice much more,
# because the algorithms ask questions that the cell lists do not answer directly:
#
# - vertices of an edge, and the edges meeting at a vertex
# - edges of a face, and the faces meeting at an edge
# - faces of a cell, and the cells meeting at a face
# - and the **orientations** of all of the above: which vertex starts an edge, which way an
#   edge runs within a face, which way a face's normal points out of its cell
#
# Anything higher-level is a search through those arrays: *the vertices of this cell* means
# cell → faces → edges → vertices. And any change in topology — a cell added, removed, or
# reconnected — invalidates a great deal of it at once.
#
# This is why mesh infrastructure is usually a library rather than part of the solver.
# Kuchařík's group uses **MSTK** (LANL, R. Garimella); the alternatives named on the slides
# are FMDB and PUMI (RPI), MOAB (Argonne), the Sierra Toolkit (Sandia), libMesh (UT Austin)
# and MFEM (LLNL). From the user's side they are all much alike.
#
# ### Geometry on a polygon
#
# Everything a finite volume scheme needs comes from two formulae. The **shoelace** area,
#
# $$A = \frac{1}{2}\sum_{k} \left(x_k\, y_{k+1} - x_{k+1}\, y_k\right)$$
#
# and the area centroid,
#
# $$\mathbf{x}_c = \frac{1}{6A}\sum_k (\mathbf{x}_k + \mathbf{x}_{k+1})
# \left(x_k\, y_{k+1} - x_{k+1}\, y_k\right)$$
#
# Both are exact for any simple polygon, of any number of sides — no quadrature, no
# approximation. Note that $A$ is **signed**: it comes out negative if the nodes wind
# clockwise. That sign is the cheapest and most reliable tangling detector there is, and §7
# uses it as one.
#
# ### Measuring a bad cell
#
# A cell can be geometrically valid and still useless. The measure Kuchařík's rezoner
# minimises is the **condition number**: split the cell into corner triangles, and for the
# corner with edge vectors $\mathbf{e}_1, \mathbf{e}_2$ take
#
# $$\kappa = \frac{|\mathbf{e}_1|^2 + |\mathbf{e}_2|^2}{V_{\triangle}},
# \qquad V_{\triangle} = \tfrac{1}{2}\left(e_{1y}e_{2x} - e_{1x}e_{2y}\right)$$
#
# For a unit square every corner gives $(1+1)/0.5 = 4$, so **4 is perfect and larger is
# worse**. The denominator makes it blow up as a corner flattens towards $180^\circ$ and go
# *negative* if the corner turns reflex, which is clamped — so one tangled cell sends the
# measure to $\sim 10^9$ and dominates any average. That is deliberate: as an objective
# function it does not rank degrees of badness among tangled meshes, it just pushes them
# all out.
#
# The condition number is defined for quadrilateral corners. It is not a fair score for a
# hexagon, whose corners are $120^\circ$ by design — §5 uses the aspect ratio there instead.

# %% [markdown]
# ## 3. The core data structure
#
# `cfphys.hydro.PolyMesh` stores node coordinates and, per cell, the node indices
# counter-clockwise. Edges and the cells either side are built on first access, from a
# dictionary keyed by the sorted node pair — an edge seen twice is interior, an edge seen
# once is on the boundary. That is the whole idea, in about fifteen lines:
#
# ```python
# table = {}
# for c, nodes in enumerate(self.cells):
#     for k in range(len(nodes)):
#         a, b = nodes[k], nodes[(k + 1) % len(nodes)]
#         table.setdefault((min(a, b), max(a, b)), []).append(c)
# ```
#
# `from_logical(x, y)` converts a structured $(n_i, n_j)$ coordinate pair into the same
# representation, so the two can be compared on identical geometry — which is what §8 does.

# %%
x, y = grid_uniform(5, 5)
m = from_logical(x, y)
print(f"4x4 quad mesh: {m.n_cells} cells, {m.n_nodes} nodes, {len(m.edges)} edges")
print(f"  sum of cell areas  = {cell_volumes(m).sum():.1f}   (domain is the unit square)")
print(f"  mean condition no. = {mesh_condition(x, y):.1f}   (4 is perfect)")
print(f"  boundary edges     = {int((m.edge_cells == -1).sum())}   (4 per side)")
print(f"  neighbours of cell 5 = {sorted(m.neighbours(5))}")
print(f"  centroid of cell 0   = {np.round(cell_centroids(m)[0], 4)}")

# %% [markdown]
# ## 4. A genuinely unstructured mesh
#
# A Voronoi tessellation of scattered points: cells are polygons with whatever number of
# sides the geometry dictates. Nothing about it can be indexed.

# %%
rng = np.random.default_rng(3)
pts = rng.random((220, 2)) * 1.4 - 0.2            # overshoot, then keep interior cells
vor = Voronoi(pts)
cells = []
for region in vor.regions:
    if not region or -1 in region:
        continue                                   # unbounded cell at the hull
    poly = vor.vertices[region]
    if poly.min() < 0.0 or poly.max() > 1.0:
        continue
    cells.append(np.array(region[::-1] if polygon_area(poly) < 0 else region))
vmesh = PolyMesh(nodes=vor.vertices, cells=cells)

sides = np.array([len(c) for c in vmesh.cells])
counts = dict(zip(*np.unique(sides, return_counts=True)))
print(f"Voronoi mesh: {vmesh.n_cells} cells, {len(vmesh.edges)} edges")
print(f"  sides per cell: min {sides.min()}, max {sides.max()}, mean {sides.mean():.2f}")
print(f"  distribution:   {({int(k): int(v) for k, v in counts.items()})}")
print(f"  total area {cell_volumes(vmesh).sum():.4f}, "
      f"max aspect ratio {aspect_ratios(vmesh).max():.2f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, (mesh, title) in zip(axes, [(vmesh, f"Voronoi: {vmesh.n_cells} polygons, 4–9 sides"),
                                    (from_logical(*grid_uniform(13, 13)), "structured: all identical")]):
    polys = [mesh.nodes[c] for c in mesh.cells]
    vols = cell_volumes(mesh)
    pc = PolyCollection(polys, array=vols, edgecolors="k", linewidths=0.5, cmap="viridis")
    ax.add_collection(pc)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", title=title)
    fig.colorbar(pc, ax=ax, label="cell area", fraction=0.046)
fig.tight_layout()
plt.show()

# %% [markdown]
# Sixteen quadrilaterals, 28 pentagons, 28 hexagons, 21 heptagons and 11 cells with eight
# or nine sides. A finite volume scheme does not care: it needs each cell's volume and the
# flux through each face, both of which are defined for any polygon. A finite difference
# scheme has nothing to say about this mesh at all — there is no $j+1$.

# %% [markdown]
# ## 5. Mesh quality across the standard test meshes
#
# These are the meshes ALE codes are benchmarked on, ported from `refs/PF2/rezone.m`.

# %%
cases = [("uniform  49x49", grid_uniform(49, 49)),
         ("random   49x49", grid_random(49, 49, amp=0.2)),
         ("ring     20x50", grid_ring(20, 50)),
         ("salzmann 101x11", grid_salzmann(101, 11)),
         ("kershaw  49x49", grid_kershaw(49, 49)),
         ("arrowhead 51x21", grid_arrowhead(51, 21)),
         ("tangled  21x21", grid_tangled(21, 21))]

print(f"{'mesh':17s} {'mean CN':>12s} {'max CN':>10s} {'min volume':>12s} "
      f"{'inverted':>9s} {'max AR':>8s}")
for name, (gx, gy) in cases:
    mesh = from_logical(gx, gy)
    vols = cell_volumes(mesh)
    cn = cell_conditions(gx, gy)
    print(f"{name:17s} {cn.mean():12.2f} {cn.max():10.2e} {vols.min():+12.3e} "
          f"{int((vols <= 0).sum()):9d} {aspect_ratios(mesh).max():8.2f}")

fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax, (name, (gx, gy)) in zip(axes.ravel(), cases):
    ax.plot(gx, gy, "-k", lw=0.4)
    ax.plot(gx.T, gy.T, "-k", lw=0.4)
    ax.set(title=name, aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
axes.ravel()[-1].axis("off")
fig.suptitle("Standard ALE test meshes")
fig.tight_layout()
plt.show()

# %% [markdown]
# What the numbers say that the pictures do not:
#
# - **ring** has a mean condition number of 4.79, barely worse than uniform, because it is
#   orthogonal in its own polar coordinates. A smooth coordinate map is not a bad mesh.
# - **kershaw** has a mean of 8.25 but a *maximum* of 57.7. The mean hides the problem; the
#   handful of worst cells is what sets the timestep and the error. Always look at the tail.
# - **arrowhead** is the worst mesh here that is still **valid** — no inverted cells, mean
#   15.2. §7 shows that smoothing it is where things go wrong.
# - **tangled** has 199 cells of negative volume out of 400, and a mean condition number of
#   $3\times10^{11}$. One number tells you the mesh is unusable.

# %% [markdown]
# ## 6. Convergence: the shoelace formula is exact, the mesh is not
#
# The area formula has no discretisation error. But a polygonal mesh approximates a curved
# boundary by chords, so the *domain* is wrong — and that error does converge.

# %%
exact_area = 0.5 * np.pi * (1.0 ** 2 - 0.5 ** 2)
print(f"half annulus, r in [0.5, 1]: exact area = {exact_area:.8f}")
print(f"{'mesh':12s} {'shoelace area':>15s} {'rel. error':>12s} {'ratio':>8s}")
prev = None
for n in (10, 20, 40, 80):
    gx, gy = grid_ring(n + 1, 2 * n + 1)
    area = cell_volumes(from_logical(gx, gy)).sum()
    err = abs(area / exact_area - 1.0)
    print(f"{f'{n}x{2 * n}':12s} {area:15.8f} {err:12.3e} "
          f"{'' if prev is None else f'{prev / err:8.2f}'}")
    prev = err

# %% [markdown]
# Error ratios of 4.00 at every refinement: **second order**. A chord cuts a circular arc
# with a sagitta of $\mathcal{O}(h^2)$, and that is the whole error — the integration is
# exact.
#
# The practical consequence is that geometric accuracy is rarely the limiting factor. If
# your scheme is second order, a straight-sided mesh is not what is holding it back; if you
# want fourth order, it is.

# %% [markdown]
# ## 7. Failure modes
#
# ### 7a. Valid cell by cell, tangled as a mesh
#
# Negative volume catches a cell turned inside out. It does **not** catch a cell that is
# merely non-convex — and a reflex corner is enough to break a reconstruction, because the
# cell's own centroid can lie outside it.

# %%
shapes = {
    "convex": np.array([[0.0, 0.0], [1.0, 0.0], [0.65, 0.65], [0.0, 1.0]]),
    "reflex": np.array([[0.0, 0.0], [1.0, 0.0], [0.35, 0.35], [0.0, 1.0]]),
    "notched": np.array([[0.0, 0.0], [1.0, 0.0], [0.06, 0.5], [1.0, 1.0], [0.0, 1.0]]),
}
for name, poly in shapes.items():
    c = polygon_centroid(poly)
    # ray-cast containment test for the centroid
    inside = False
    for k in range(len(poly)):
        a, b = poly[k], poly[(k + 1) % len(poly)]
        if (a[1] > c[1]) != (b[1] > c[1]):
            if c[0] < a[0] + (c[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]):
                inside = not inside
    print(f"{name:8s} area {polygon_area(poly):+.4f}  centroid {np.round(c, 4)}  "
          f"condition {cell_condition(poly) / len(poly):11.4g}  centroid inside: {inside}")

# %% [markdown]
# All three have **positive area**, so a volume check passes all three. The condition
# number separates them instantly: 5.19 for the convex cell, $\sim\!10^{11}$ for both
# non-convex ones, because a reflex corner has a negative triangle area and gets clamped.
#
# The deep notch shows why this matters beyond tidiness: its **centroid lies outside the
# cell**. Every reconstruction in notebooks `19`–`20` is a Taylor expansion about the cell
# centroid, and a centroid outside its own cell makes that expansion meaningless. This is
# why production codes carry a quality measure and not just a volume sign.
#
# ### 7b. Smoothing can tangle a valid mesh
#
# The cheapest rezoner replaces each node by a weighted average of its eight neighbours. On
# a near-Cartesian mesh that is fine. On the arrowhead strip — valid, but strongly skewed —
# it averages across logical directions that are nowhere near perpendicular.

# %%
from cfphys.hydro import rezone_laplace_2d, rezone_winslow_2d

gx, gy = grid_arrowhead(51, 21)
print(f"{'passes':>7s} {'Laplace mean CN':>18s} {'Laplace inverted':>18s} "
      f"{'Winslow mean CN':>18s} {'Winslow inverted':>18s}")
lx, ly = gx.copy(), gy.copy()
wx, wy = gx.copy(), gy.copy()
rows = []
for passes in range(0, 21):
    if passes:
        lx, ly = rezone_laplace_2d(lx, ly)
        wx, wy = rezone_winslow_2d(wx, wy)
    if passes in (0, 1, 5, 20):
        rows.append((passes,
                     mesh_condition(lx, ly), int((cell_volumes(from_logical(lx, ly)) <= 0).sum()),
                     mesh_condition(wx, wy), int((cell_volumes(from_logical(wx, wy)) <= 0).sum())))
for r in rows:
    print(f"{r[0]:7d} {r[1]:18.2e} {r[2]:18d} {r[3]:18.2f} {r[4]:18d}")

# %% [markdown]
# **One pass** of Laplace smoothing takes the mean condition number of a *valid* mesh from
# 15.2 to $1.1\times10^{6}$, with zero inverted cells — so it has created reflex corners
# that were not there, exactly the state §7a just showed a volume check cannot see. By 20
# passes 8 cells are fully inverted and the mesh is dead.
#
# Winslow smoothing, which weights by the mesh's own metric rather than by $x$ and $y$,
# goes 15.24 → 15.12 → 14.93 → 14.73 over the same passes, monotonically improving, with no
# inverted cells at any point.
#
# This is the central practical fact about rezoning and the reason notebook `19` does not
# simply use the cheapest smoother.
#
# ### 7c. The connectivity scan that quietly dominates the runtime
#
# `PolyMesh.neighbours` scans the whole edge list for every query. For 4,096 cells that is
# 8,000 comparisons per lookup, and a solver does it once per cell per step.

# %%
ni = nj = 65
sx, sy = grid_uniform(ni, nj)
qmesh = from_logical(sx, sy)
_ = qmesh.edges
nc = qmesh.n_cells


def build_adjacency(mesh):
    adj = [[] for _ in range(mesh.n_cells)]
    for a, b in mesh.edge_cells:
        if b >= 0:
            adj[a].append(int(b))
            adj[b].append(int(a))
    return adj


t0 = time.perf_counter()
adj = build_adjacency(qmesh)
t_build = time.perf_counter() - t0

reps = 20000
t0 = time.perf_counter()
for k in range(reps):
    nb = adj[k % nc]
t_table = (time.perf_counter() - t0) / reps

t0 = time.perf_counter()
for k in range(reps):
    c = k % nc
    i, j = divmod(c, nj - 1)
    nb = [(i + di) * (nj - 1) + (j + dj) for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1))
          if 0 <= i + di < ni - 1 and 0 <= j + dj < nj - 1]
t_index = (time.perf_counter() - t0) / reps

t0 = time.perf_counter()
for k in range(300):
    nb = qmesh.neighbours(k % nc)
t_scan = (time.perf_counter() - t0) / 300

print(f"{nc} cells, neighbour lookup:")
print(f"  structured index arithmetic   {t_index * 1e6:10.3f} us")
print(f"  precomputed adjacency table   {t_table * 1e6:10.3f} us   "
      f"(built once in {t_build * 1e3:.1f} ms)")
print(f"  scanning the edge list        {t_scan * 1e6:10.3f} us   "
      f"({t_scan / t_table:.0f}x the table)")

# %% [markdown]
# The scan is **tens of thousands of times** slower than a table built once — 26,000x on
# this run. The lesson is not
# "unstructured meshes are slow" — it is that the generality has to be paid for *once*, at
# setup, into an array. Pay it per query and the mesh infrastructure becomes the simulation.
#
# One caveat on the other two rows: the adjacency table comes out *faster* than index
# arithmetic here, which is a Python artefact — the arithmetic is interpreted while the
# table lookup is a single C-level list index. In compiled code the ordering reverses, and
# that is the gap notebook `04` §5 measured.

# %% [markdown]
# ## 8. Cost and comparison
#
# The same 64×64 quadrilateral mesh, stored both ways.

# %%
struct_bytes = sx.nbytes + sy.nbytes
unstruct_bytes = qmesh.memory_bytes()
print(f"identical geometry, {qmesh.n_cells} cells:")
print(f"  structured   {struct_bytes:9d} B   two coordinate arrays, nothing else")
print(f"  unstructured {unstruct_bytes:9d} B   {unstruct_bytes / struct_bytes:.1f}x")
print(f"     nodes      {qmesh.nodes.nbytes:9d} B")
print(f"     cell lists {sum(c.nbytes for c in qmesh.cells):9d} B")
print(f"     edges      {qmesh.edges.nbytes:9d} B")
print(f"     edge cells {qmesh.edge_cells.nbytes:9d} B")

# %% [markdown]
# **Seven times the memory for exactly the same mesh**, and this stores only edges — not
# edge orientations, not node-to-cell, not any of the 3D face arrays. A real 3D
# unstructured representation runs an order of magnitude above its structured equivalent,
# which is what the slides mean by "huge memory".
#
# | | structured | unstructured |
# |---|---|---|
# | Memory, same mesh | 1x | **~7x** (2D, edges only) |
# | Neighbour access | index arithmetic | table lookup, or a search |
# | Cell shapes | one | **any polygon / polyhedron** |
# | Domains | boxes, and smooth maps of boxes | **anything** |
# | Local refinement | hard | **natural** |
# | Code complexity | low | high; usually a library |
#
# **When to use which.** If the domain is a box or a smooth map of one — a tube, an
# annulus, a wedge — use structured and keep the memory, the speed and the simplicity.
# Reach for unstructured when the geometry genuinely demands it, when you need local
# refinement, or when the topology has to change during the run.
#
# Notebooks `18`–`21` use *structured, moving* meshes: logical $(i,j)$ indexing, so
# neighbours stay free, but node coordinates that change every step. That combination
# covers most of laser-plasma hydrodynamics and avoids almost all of the cost in this
# notebook — the geometry has to be recomputed each cycle, but the connectivity never
# changes.

# %% [markdown]
# ## 9. Exercises
#
# 1. `PolyMesh` stores edges but not orientations. Add a signed edge-of-cell structure so
#    that a face flux can be accumulated into both neighbours with the correct sign, and
#    verify on the Voronoi mesh that $\sum_{\text{faces}} \mathbf{n}\,\ell = 0$ for every
#    cell (the discrete divergence of a constant).
# 2. Compute the area of the half annulus with *curved* cell edges, by replacing the chord
#    with its exact arc contribution. Does the convergence in §6 improve from second order
#    to exact?
# 3. The condition number of §2 is unfair to hexagons. Find a quality measure that is scale
#    invariant and gives its optimum for a *regular* $n$-gon for every $n$, and score the
#    Voronoi mesh with it.
# 4. Build a mesh with local refinement: start from a uniform quad mesh and split selected
#    cells into four. The hanging nodes break the "edge seen twice is interior" assumption
#    in `_build_edges` — find out how, and decide whether to fix the data structure or the
#    mesh.
#
# ## 10. References
#
# - Kuchařík, *Unstructured meshes* (`refs/PF2/unstruct.pdf`) — the classification,
#   comparison table, representation requirements and library list of §2.
# - Kuchařík, *Fluid Simulations of Laser-Produced Plasmas* (`refs/PF2/main.pdf`) — the
#   mesh requirements of a staggered ALE code.
# - Garimella et al., *MSTK — a flexible infrastructure library for developing mesh-based
#   applications*, LANL; https://github.com/MeshToolkit/MSTK.
# - Knupp, *Algebraic mesh quality metrics*, SIAM J. Sci. Comput. 23 (2001) 193 — the
#   condition number of §2 as a quality measure.
# - Kershaw, *Differencing of the diffusion equation in Lagrangian hydrodynamic codes*,
#   J. Comput. Phys. 39 (1981) 375 — the Z-mesh of §5.
# - Reference implementation: `refs/PF2/rezone.m` (all the test meshes).
# - Implementation: `shared/cfphys/hydro/mesh.py`.
