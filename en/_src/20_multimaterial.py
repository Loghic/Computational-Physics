# %% [markdown]
# # 20 — Multi-material cells and interface reconstruction
#
# **What this is for.** Everything so far has assumed one material. A real laser-plasma
# target is not one material: a plastic ablator on an aluminium foil, a gold cone, a gas
# fill. A Lagrangian mesh (`18`) handles that perfectly — a material interface sits on a
# mesh line and stays there forever, which was the whole argument of that notebook.
#
# The moment you rezone (`19`), that stops being true. The new mesh does not respect the old
# interface, and a cell ends up holding two materials at once. Such a cell has **no single
# density, no single pressure and no single temperature**, so the equation of state cannot
# be evaluated and the Lagrangian step has nothing to work with.
#
# The standard fix is to store, per cell and per material, a **volume fraction**
# $\alpha_{c,k}$ and separate thermodynamic state — and then, whenever geometry is needed,
# to *reconstruct* where the interface runs inside the cell. Nothing in $\alpha$ says where
# it is; that has to be inferred. The methods differ only in what they infer it from, and
# this notebook measures how much that choice is worth.
#
# **Read before:** `17_unstructured_meshes` §2 (polygon geometry, the shoelace formula),
# `19_ale_remap` §2 (reconstruction and the remap this feeds into).
# **Next:** `21_physics_models` closes the system with real material physics.

# %%
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection

from cfphys.hydro import (UNIT_SQUARE, cell_polygon, clip_halfplane, clipped_fraction,
                          find_offset, grid_uniform, interface_length, interface_segment,
                          material_polygons, mof_normal, reconstruct_interface,
                          sample_centroids, sample_fractions, slic_normals,
                          symmetric_difference, youngs_normals)
from cfphys.util import use_style

use_style()

# %% [markdown]
# ## 2. Theory
#
# ### What a mixed cell stores
#
# For each material $k$ present in cell $c$:
#
# - the **volume fraction** $\alpha_{c,k}$, with $\sum_k \alpha_{c,k} = 1$,
# - its own $\rho_{c,k}$, $\varepsilon_{c,k}$, $p_{c,k}$,
# - optionally its **centroid** $\mathbf{x}_{c,k}$ — one extra vector per material per cell,
#   which turns out to buy a great deal.
#
# Splitting cell $c$ into polygons $c_k$, one per material, is **interface reconstruction**.
# Three families:
#
# ### SLIC / onion skin
#
# Force the interface normal onto a coordinate axis. The interface inside every cell is then
# parallel to a mesh line, so a diagonal interface comes back as a staircase. Trivially
# cheap, and its errors are geometric rather than small.
#
# ### Youngs' VOF / PLIC
#
# $\alpha$ falls from 1 inside the material to 0 outside, so its gradient points out of the
# material:
#
# $$\mathbf{n}_c = -\frac{\nabla \alpha}{|\nabla \alpha|}$$
#
# evaluated by finite differences on the volume fractions of the **neighbouring** cells.
# Given the normal, the line's offset $d$ is fixed by requiring the clipped area to equal
# $\alpha$ exactly:
#
# $$\frac{\left|\text{clip}\left(c,\ \mathbf{n}\cdot\mathbf{x} \le d\right)\right|}{|c|}
# = \alpha_c$$
#
# This is **piecewise linear interface calculation** (PLIC) and it is the workhorse.
#
# ### Moment of Fluid (MOF)
#
# Also store the material centroid. Then choose the normal angle $\theta$ whose
# reconstruction best reproduces that stored centroid:
#
# $$\theta^* = \arg\min_\theta
# \left\|\mathbf{x}_c\!\left(\text{clip}(c, \mathbf{n}(\theta), d(\theta,\alpha))\right)
# - \mathbf{x}_c^{\text{stored}}\right\|$$
#
# MOF needs **no neighbours at all** — the extra moment replaces them. That matters on an
# unstructured mesh, where "the neighbour in the $x$ direction" may not exist, and near a
# boundary, where it does not. The price is an optimisation per mixed cell per cycle.
#
# ### Volume is exact in all three
#
# Every method fixes $d$ from $\alpha$ by construction, so **every method reproduces the
# stored volume fraction exactly**. §4 verifies that to $10^{-14}$. The methods cannot be
# ranked by conservation; they can only be ranked by *where* they put the material. The
# honest score is therefore the **symmetric difference** — the area on which the
# reconstruction and the truth disagree — not the interface length, which can come out right
# by accident.
#
# ### Why this feeds back into `19`
#
# Once cells are split, the ALE remap of `19` has to be generalised: instead of intersecting
# a new cell with old *cells*, intersect it with all their **material polygons** $c_k$, and
# remap $\alpha_{c,k}$ and $\mathbf{x}_{c,k}$ alongside the fluid quantities. The Lagrangian
# step needs an extra **closure model** to say how the materials inside one cell share the
# volume change. Both are beyond this notebook; the reconstruction below is the prerequisite
# for either.

# %% [markdown]
# ## 3. The core algorithm
#
# Two primitives, and everything is built from them.
#
# **Clip a polygon by a halfplane** (Sutherland-Hodgman): walk the edges, keep the vertices
# on the inside, and insert the crossing point wherever an edge changes side.
#
# ```python
# for k in range(m):
#     a, b = poly[k], poly[(k + 1) % m]
#     fa, fb = n @ a - d, n @ b - d
#     if fa <= 0.0:
#         out.append(a)
#     if fa * fb < 0.0:
#         out.append(a + (b - a) * fa / (fa - fb))
# ```
#
# **Find the offset** that hits a given volume fraction. The clipped area is a monotone
# function of $d$, so bisection cannot fail and nothing cleverer is needed:
#
# ```python
# lo, hi = (poly @ n).min(), (poly @ n).max()
# for _ in range(60):
#     mid = 0.5 * (lo + hi)
#     if clipped_fraction(poly, n, mid) < alpha:
#         lo = mid
#     else:
#         hi = mid
# ```

# %%
print("clipping and offset-finding on the unit square")
print(f"  fraction below x = 0.5     : {clipped_fraction(UNIT_SQUARE, [1, 0], 0.5):.6f}  (exact 0.5)")
print(f"  offset giving alpha = 0.25 : {find_offset(UNIT_SQUARE, [1, 0], 0.25):.10f}  (exact 0.25)")
seg = interface_segment(UNIT_SQUARE, [0.6, 0.8], 0.37)
print(f"  interface for n=(0.6,0.8), alpha=0.37: {np.round(seg[0], 4)} -> {np.round(seg[1], 4)}")
print(f"  area it cuts off           : "
      f"{clipped_fraction(UNIT_SQUARE, [0.6, 0.8], find_offset(UNIT_SQUARE, [0.6, 0.8], 0.37)):.10f}")

# %% [markdown]
# ## 4. Minimal example: a circle, reconstructed three ways

# %%
R, CX, CY = 0.3, 0.5, 0.5
circle = lambda X, Y: (X - CX) ** 2 + (Y - CY) ** 2 <= R ** 2

NG = 21
gx, gy = grid_uniform(NG, NG)
alpha = sample_fractions(circle, gx, gy, nsub=80)
centroids = sample_centroids(circle, gx, gy, nsub=80)


def mof_normals(alpha, centroids, gx, gy):
    """MOF normal in every mixed cell; pure cells get a placeholder that is never used."""
    out = np.zeros(alpha.shape + (2,))
    out[..., 0] = 1.0
    for i in range(alpha.shape[0]):
        for j in range(alpha.shape[1]):
            if 1e-9 < alpha[i, j] < 1.0 - 1e-9 and np.all(np.isfinite(centroids[i, j])):
                out[i, j] = mof_normal(cell_polygon(gx, gy, i, j), alpha[i, j],
                                       centroids[i, j])
    return out


methods = {"SLIC (onion skin)": slic_normals(alpha),
           "Youngs / PLIC": youngs_normals(alpha),
           "MOF": mof_normals(alpha, centroids, gx, gy)}

print(f"volume fractions: {int(((alpha > 1e-9) & (alpha < 1 - 1e-9)).sum())} mixed cells, "
       f"{int((alpha >= 1 - 1e-9).sum())} pure")
print(f"total material area from alpha = {alpha.sum() / (NG - 1) ** 2:.6f}   "
      f"(exact pi R^2 = {np.pi * R ** 2:.6f})")
print()
print(f"{'method':20s} {'max alpha error':>16s} {'interface length':>18s} "
      f"{'exact':>9s} {'symmetric diff':>16s}")
for name, nrm in methods.items():
    worst = 0.0
    for i in range(alpha.shape[0]):
        for j in range(alpha.shape[1]):
            if 1e-12 < alpha[i, j] < 1 - 1e-12:
                poly = cell_polygon(gx, gy, i, j)
                d = find_offset(poly, nrm[i, j], alpha[i, j])
                worst = max(worst, abs(clipped_fraction(poly, nrm[i, j], d) - alpha[i, j]))
    segs = reconstruct_interface(alpha, gx, gy, nrm)
    print(f"{name:20s} {worst:16.3e} {interface_length(segs):18.4f} "
          f"{2 * np.pi * R:9.4f} {symmetric_difference(alpha, gx, gy, nrm, circle, nsub=50):16.3e}")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
theta = np.linspace(0, 2 * np.pi, 400)
for ax, (name, nrm) in zip(axes, methods.items()):
    polys = material_polygons(alpha, gx, gy, nrm)
    ax.add_collection(PolyCollection(polys, facecolors="#4c78a8", alpha=0.55,
                                     edgecolors="none"))
    ax.add_collection(LineCollection(reconstruct_interface(alpha, gx, gy, nrm),
                                     colors="k", linewidths=1.6))
    ax.plot(gx, gy, "-", color="0.85", lw=0.5)
    ax.plot(gx.T, gy.T, "-", color="0.85", lw=0.5)
    ax.plot(CX + R * np.cos(theta), CY + R * np.sin(theta), "r--", lw=1.4)
    ax.set(xlim=(0.1, 0.9), ylim=(0.1, 0.9), aspect="equal", title=name)
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("A circle reconstructed from volume fractions on a 20x20 mesh "
             "(red dashed = truth)")
fig.tight_layout()
plt.show()

# %% [markdown]
# **Every method reproduces $\alpha$ to $10^{-14}$.** The volume is not what distinguishes
# them — it never is. The two useful columns are the last two, and they disagree with each
# other in a way worth understanding:
#
# SLIC's interface is **longer than the truth** (2.20 against 1.885) because a staircase is
# longer than the arc it approximates. Youngs' and MOF's are **shorter** (1.75, 1.77),
# because a chord is shorter than its arc — and MOF's being closer to the truth in length
# does not by itself mean much (§6 explains why).
#
# The symmetric difference ranks them unambiguously: SLIC $9.4\times10^{-3}$, Youngs
# $3.4\times10^{-3}$ — about three times better — and MOF $4.5\times10^{-4}$, another
# factor of **7.5** below Youngs, on a *curved* interface it has no particular right to
# resolve well.
#
# ## 5. Behaviour: a straight interface, which is the case PLIC should nail

# %%
print("a straight interface at various angles, 8x8 cells")
print(f"{'angle':>7s} {'SLIC':>12s} {'Youngs':>12s} {'MOF':>12s}   (symmetric difference)")
for angle in (0.0, 15.0, 30.0, 45.0, 63.0, 75.0):
    t = np.radians(angle)
    nx_, ny_ = np.cos(t), np.sin(t)
    d0 = 0.5 * (nx_ + ny_)
    half = lambda X, Y, a=nx_, b=ny_, d=d0: (a * X + b * Y) <= d
    lx, ly = grid_uniform(9, 9)
    la = sample_fractions(half, lx, ly, nsub=200)
    lc = sample_centroids(half, lx, ly, nsub=200)
    row = [symmetric_difference(la, lx, ly, slic_normals(la), half, nsub=80),
           symmetric_difference(la, lx, ly, youngs_normals(la), half, nsub=80),
           symmetric_difference(la, lx, ly, mof_normals(la, lc, lx, ly), half, nsub=80)]
    print(f"{angle:6.0f}d {row[0]:12.3e} {row[1]:12.3e} {row[2]:12.3e}")

# %% [markdown]
# This is the decisive comparison, because a straight interface is *exactly* representable
# by a piecewise linear reconstruction — any error here is the normal being wrong, nothing
# else.
#
# **MOF is essentially exact** at every angle: $5\times10^{-6}$ at 30°, $1\times10^{-5}$ at
# 63°. With the centroid available, the single line that matches both the area and the
# first moment *is* the true interface.
#
# **Youngs is about a thousand times worse** at those angles — $7\times10^{-3}$ — because a
# central difference of neighbouring volume fractions is not the gradient of a
# discontinuity. It is exact only at the angles its stencil happens to see: at 0° and 45°
# it drops to the $10^{-4}$ range and effectively ties MOF. Those are lucky angles, and a
# benchmark that only tests them will conclude the two methods are equivalent.
#
# **SLIC is bad everywhere except 0°**, where it is exact by construction and the other two
# are not uniquely better.
#
# ## 6. Convergence

# %%
print("circle, R = 0.3: symmetric difference against the exact disc")
print(f"{'mesh':>9s} {'SLIC':>12s} {'order':>6s} {'Youngs':>12s} {'order':>6s}"
      f"{'   SLIC length':>15s} {'Youngs length':>14s} {'exact':>8s}")
prev = None
for ng in (11, 21, 41, 81):
    cx_, cy_ = grid_uniform(ng, ng)
    ca = sample_fractions(circle, cx_, cy_, nsub=40)
    row = []
    lengths = []
    for nrm in (slic_normals(ca), youngs_normals(ca)):
        row.append(symmetric_difference(ca, cx_, cy_, nrm, circle, nsub=30))
        lengths.append(interface_length(reconstruct_interface(ca, cx_, cy_, nrm)))
    o = ["", ""] if prev is None else [f"{np.log2(p / v):6.2f}" for p, v in zip(prev, row)]
    print(f"{f'{ng - 1}x{ng - 1}':>9s} {row[0]:12.3e} {o[0]:>6s} {row[1]:12.3e} {o[1]:>6s}"
          f"{lengths[0]:15.4f} {lengths[1]:14.4f} {2 * np.pi * R:8.4f}")
    prev = row

# %% [markdown]
# Both methods converge in the symmetric difference at roughly **first order**, with Youngs
# a constant factor of 2–3 below SLIC. First order is the ceiling for any piecewise linear
# reconstruction of a curved interface: the chord error in one cell is
# $\mathcal{O}(h^2)$ in area, there are $\mathcal{O}(1/h)$ mixed cells, and the product is
# $\mathcal{O}(h)$.
#
# The interface *length* behaves quite differently, and this is the famous part. Youngs'
# length climbs towards the exact 1.885 as the mesh refines. **SLIC's climbs away from
# it** — 2.00, 2.20, 2.30, 2.35 — heading for $8R = 2.4$, the Manhattan perimeter of the
# circle. This is the staircase paradox: a staircase converges to the circle *pointwise*
# while its length converges to something 27% too large.
#
# The practical consequence: never use interface length as a verification metric for an
# interface reconstruction. It can diverge while the reconstruction converges.

# %% [markdown]
# ## 7. Failure modes
#
# ### 7a. Features smaller than a few cells simply do not exist

# %%
circle_h = 1.0 / 20
print(f"circle of shrinking radius on a fixed 20x20 mesh (h = {circle_h})")
print(f"{'R / h':>7s} {'mixed cells':>12s} {'symdiff / area':>15s} {'length / exact':>15s}")
for R2 in (0.30, 0.15, 0.08, 0.05, 0.03):
    small = lambda X, Y, r=R2: (X - 0.5) ** 2 + (Y - 0.5) ** 2 <= r ** 2
    sx, sy = grid_uniform(21, 21)
    sa = sample_fractions(small, sx, sy, nsub=80)
    nrm = youngs_normals(sa)
    segs = reconstruct_interface(sa, sx, sy, nrm)
    print(f"{R2 / circle_h:7.1f} {int(((sa > 1e-9) & (sa < 1 - 1e-9)).sum()):12d} "
          f"{symmetric_difference(sa, sx, sy, nrm, small, nsub=50) / (np.pi * R2 ** 2):15.3f} "
          f"{interface_length(segs) / (2 * np.pi * R2):15.3f}")

# %% [markdown]
# At $R = 6h$ the reconstruction is wrong on 1.2% of the material's area. At $R = h$ it is
# wrong on 4.9%, and the reconstructed interface is only **59%** of the true length — four
# mixed cells cannot describe a circle. At $R = 0.6h$ the error reaches **18%** of the
# area.
#
# So **a material feature needs a radius of at least about three cells** to be represented
# at all, and that is a hard floor independent of which reconstruction you choose. This is
# why laser-plasma simulations of thin foils are run with the mesh resolution set by the
# foil thickness, not by the hydrodynamic scales.
#
# ### 7b. A corner cannot be a line
#
# PLIC puts **one** line in each cell. A cell containing a corner — where two interfaces
# meet, or a material comes to a point — has no linear description at all.

# %%
wedge = lambda X, Y: (Y <= X) & (Y <= 1.0 - X)      # a triangle with an apex at (0.5, 0.5)
print("a wedge apex: two straight interfaces meeting inside one cell")
print(f"{'mesh':>9s} {'SLIC':>12s} {'order':>6s} {'Youngs':>12s} {'order':>6s} "
      f"{'MOF':>12s} {'order':>6s}")
prev = None
for ng in (11, 21, 41):
    wx, wy = grid_uniform(ng, ng)
    wa = sample_fractions(wedge, wx, wy, nsub=60)
    wc = sample_centroids(wedge, wx, wy, nsub=60)
    row = [symmetric_difference(wa, wx, wy, nrm, wedge, nsub=30)
           for nrm in (slic_normals(wa), youngs_normals(wa),
                       mof_normals(wa, wc, wx, wy))]
    o = ["", "", ""] if prev is None else [f"{np.log2(p / v):6.2f}" for p, v in zip(prev, row)]
    print(f"{f'{ng - 1}x{ng - 1}':>9s} {row[0]:12.3e} {o[0]:>6s} {row[1]:12.3e} {o[1]:>6s} "
          f"{row[2]:12.3e} {o[2]:>6s}")
    prev = row

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
wx, wy = grid_uniform(13, 13)
wa = sample_fractions(wedge, wx, wy, nsub=60)
wc = sample_centroids(wedge, wx, wy, nsub=60)
for ax, (name, nrm) in zip(axes, (("Youngs / PLIC", youngs_normals(wa)),
                                  ("MOF", mof_normals(wa, wc, wx, wy)))):
    ax.add_collection(PolyCollection(material_polygons(wa, wx, wy, nrm),
                                     facecolors="#e45756", alpha=0.55, edgecolors="none"))
    ax.add_collection(LineCollection(reconstruct_interface(wa, wx, wy, nrm),
                                     colors="k", linewidths=1.6))
    ax.plot(wx, wy, "-", color="0.85", lw=0.5)
    ax.plot(wx.T, wy.T, "-", color="0.85", lw=0.5)
    ax.plot([0, 0.5, 1, 0], [0, 0.5, 0, 0], "b--", lw=1.4)
    ax.set(xlim=(0, 1), ylim=(0, 0.6), aspect="equal", title=f"{name}: the apex cell")
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("A wedge apex is the one shape a single line per cell cannot represent")
fig.tight_layout()
plt.show()

# %% [markdown]
# Away from the apex the interface is straight and both methods handle it. The apex cell is
# the irreducible error, and it is why the convergence rates here are what they are:
#
# - **SLIC: exactly first order** (ratios of 2.00), and the slowest.
# - **Youngs: order 1.5–1.6**, better than first because away from the apex it converges
#   faster and the apex is only one cell out of many.
# - **MOF: about first order** (0.66, 0.97), and the lowest error throughout — between 1.8
#   and 4.9 times below Youngs and 30 to 40 times below SLIC, the gap narrowing as the mesh
#   refines. The extra moment cannot invent a second line, but it does place the one line
#   much better.
#
# Note MOF's *order* is worse than Youngs' here even though its error is lower, so the two
# are converging towards a crossover. Asymptotic order and practical accuracy are different
# questions, and at the resolutions anybody actually runs, MOF wins.
#
# Representing a corner properly needs more than one line per cell per material — that is
# what the MOF literature's multi-material, multi-polygon extensions are for, and it is
# genuinely hard.
#
# ### 7c. Youngs' normal needs neighbours that may not be there
#
# `youngs_normals` uses `np.gradient`, which falls back to one-sided differences at the
# array edge. On a boundary cell the stencil is lopsided, and the normal is biased
# accordingly. On an *unstructured* mesh it is worse than biased: there is no "the cell in
# the $+x$ direction" to difference against, and the gradient has to be reconstructed by
# least squares over whatever neighbours exist (`19` §2), which introduces its own error
# before the interface is even placed.
#
# MOF has no such problem anywhere — it never looks outside the cell. That, more than the
# accuracy in §5, is why it was invented.

# %% [markdown]
# ## 8. Cost and comparison

# %%
t0 = time.perf_counter()
for _ in range(500):
    find_offset(UNIT_SQUARE, [0.6, 0.8], 0.37)
t_offset = (time.perf_counter() - t0) / 500

t0 = time.perf_counter()
for _ in range(500):
    youngs_normals(np.random.random((5, 5)))
t_youngs = (time.perf_counter() - t0) / 500

t0 = time.perf_counter()
for _ in range(10):
    mof_normal(UNIT_SQUARE, 0.37, np.array([0.3, 0.35]))
t_mof = (time.perf_counter() - t0) / 10

print(f"find_offset, one cell (60 bisections)   {t_offset * 1e3:9.3f} ms")
print(f"youngs_normals, a whole 4x4 field       {t_youngs * 1e3:9.3f} ms")
print(f"mof_normal, ONE cell                    {t_mof * 1e3:9.3f} ms"
      f"   ({t_mof / t_offset:.0f}x one offset solve)")

# %% [markdown]
# | | SLIC | Youngs / PLIC | MOF |
# |---|---|---|---|
# | Stored per material per cell | $\alpha$ | $\alpha$ | $\alpha$ **and** $\mathbf{x}_c$ |
# | Needs neighbours | yes | yes | **no** |
# | Volume reproduced | exact | exact | exact |
# | Straight interface | only axis-aligned | ~$10^{-3}$ | **~$10^{-5}$, exact in effect** |
# | Curved interface, order | 1 | 1 | 1 |
# | Corner in a cell | poor | fair | best, still first order |
# | Cost per mixed cell | 1 offset solve | 1 offset solve + a difference | **~80 offset solves** |
# | Works on unstructured meshes | awkwardly | awkwardly | **naturally** |
#
# The cost row is the honest objection to MOF, and the numbers above are from an
# unoptimised Python implementation — a coarse 72-point angular scan followed by golden
# section refinement, each evaluation a fresh bisection. A production implementation
# exploits that the centroid defect is piecewise smooth in $\theta$ and solves it in a few
# Newton steps, bringing the ratio to single digits rather than eighty.
#
# **What to use.** Youngs' PLIC is the default and is in most production codes: cheap,
# robust, good enough, well understood. MOF earns its cost when interfaces must stay sharp
# over many cycles, when the mesh is unstructured, or when there are more than two materials
# in a cell — the case where "which neighbour" stops having an answer. SLIC is of historical
# and pedagogical interest; the staircase of §6 is why.
#
# **Where this goes next.** The reconstruction here is static: given $\alpha$, draw the
# interface. A multi-material ALE code does this every cycle and then *moves* the
# interface — which needs the closure model of §2 in the Lagrangian step, and the
# material-polygon intersections of §2 in the remap. The velocity remap problem flagged in
# `19` §8 becomes harder still, because kinetic energy is nonlinear and now there are
# several materials sharing a node.

# %% [markdown]
# ## 9. Exercises
#
# 1. Advect the circle of §4 through one full revolution of a solid-body rotation, by
#    remapping $\alpha$ each step with the conservative remap of `19`, and reconstructing
#    the interface afresh each cycle. How much area is lost after one revolution with
#    Youngs, and with MOF (remapping the centroid too)? This is Zalesak's disc, the standard
#    interface-advection benchmark.
# 2. §5 found Youngs exact at 0° and 45° and poor in between. Derive why from the
#    central-difference stencil, and predict the angle of worst error before measuring it.
# 3. Implement a three-material cell: two interfaces, three fractions summing to 1. Which
#    pair do you reconstruct first, and does the answer depend on the order? (It does. This
#    is the "material ordering" problem, and it is why onion-skin reconstructions persisted
#    as long as they did.)
# 4. Replace the angular scan in `mof_normal` with a Newton iteration on
#    $\mathrm{d}\|\mathbf{x}_c - \mathbf{x}_c^{\text{stored}}\|/\mathrm{d}\theta$. How many
#    evaluations does it need, and on which cells does it find the wrong local minimum?
#
# ## 10. References
#
# - Kuchařík, *Fluid Simulations of Laser-Produced Plasmas* (`refs/PF2/main.pdf`) — the
#   multi-material ALE section: what a mixed cell stores, closure models, and the
#   generalised remap of §2.
# - Youngs, *Time-dependent multi-material flow with large fluid distortion*, AWE report,
#   in *Numerical Methods for Fluid Dynamics* (1982) — the gradient normal of §2.
# - Dyadechko, Shashkov, *Moment-of-fluid interface reconstruction*, J. Comput. Phys. 227
#   (2008) 5361 — MOF.
# - Kuchařík, Garimella, Schofield, Shashkov, *A comparative study of interface
#   reconstruction methods for multi-material ALE simulations*, J. Comput. Phys. 229 (2010)
#   2432 — the comparison this notebook reproduces in miniature.
# - Kuchařík, Shashkov, *Conservative multi-material remap for staggered multi-material
#   arbitrary Lagrangian-Eulerian methods*, J. Comput. Phys. 258 (2014) 268.
# - Noh, Woodward, *SLIC (Simple Line Interface Calculation)*, Lecture Notes in Physics 59
#   (1976) 330.
# - Rider, Kothe, *Reconstructing volume tracking*, J. Comput. Phys. 141 (1998) 112 — the
#   staircase behaviour of §6 and a survey of PLIC variants.
# - Implementation: `shared/cfphys/hydro/multimat.py`.
