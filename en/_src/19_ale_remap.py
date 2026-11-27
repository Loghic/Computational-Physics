# %% [markdown]
# # 19 — ALE: rezoning, reconstruction and conservative remap
#
# **What this method is for.** Notebook `18` ended with a mesh squeezed to a third of its
# original width on a *gentle* test problem, and a Noh run that compressed cells by a factor
# of 6.3. Keep going and a cell reaches zero volume, $\rho = m/V$ diverges, and the
# simulation ends. In two dimensions the failure is worse than that: cells shear and tangle
# without ever reaching zero volume, so the run continues — on an invalid mesh, silently.
#
# **A**rbitrary **L**agrangian-**E**ulerian is the standard answer, and it is a loop of three
# steps:
#
# 1. **Lagrangian step** — advance the solution with the mesh moving with the fluid (`18`).
# 2. **Rezone** — decide where the nodes *should* be, and move them there.
# 3. **Remap** — transfer every quantity from the old mesh to the new one.
#
# "Arbitrary" is the operative word: with no rezoning at all it is pure Lagrangian, with the
# nodes put back exactly where they started it is Eulerian, and the useful regime is a small
# fraction of the way in between. §8 measures that whole range on one problem.
#
# Step 3 is where the difficulty lives. The remap runs **every cycle**, so it must conserve
# mass exactly (not nearly), must not create new extrema, and must not smear the solution —
# because whatever it does, it does hundreds or thousands of times.
#
# **Read before:** `18_lagrangian_hydro` (the Lagrangian step and why the mesh degrades),
# `17_unstructured_meshes` §2 and §7b (mesh quality, and why the cheap smoother tangles
# meshes), `13_fvm` §2–§3 (reconstruction and limiting, in the flux setting).
# **Next:** `20_multimaterial` generalises the remap to cells holding more than one material.

# %%
import numpy as np
import matplotlib.pyplot as plt

from cfphys.hydro import (LagrangianState, TEST_FUNCTIONS, barth_jespersen, cell_averages,
                          cell_volumes, eval_reconstruction, exact_solution, from_logical,
                          grid_arrowhead, grid_kershaw, grid_random, grid_ring,
                          lagrangian_init, lagrangian_step, lagrangian_timestep,
                          mesh_condition, orthogonality, reconstruct_slopes, remap_1d,
                          remap_errors, rezone_laplace_2d, rezone_tensor,
                          rezone_winslow_2d)
from cfphys.util import use_style

use_style()
GAMMA = 1.4

# %% [markdown]
# ## 2. Theory
#
# ### Rezoning: where should the nodes go?
#
# The question has no unique answer, which is why there is a literature rather than a
# formula. Three approaches, in increasing order of cost and robustness:
#
# **Laplace (weighted average).** Replace each node by a weighted average of its
# neighbours. In 2D, with weights 4 for the node, 2 for the four edge neighbours and 1 for
# the four diagonals:
#
# $$\mathbf{x}_{i,j} \leftarrow \frac{4\,\mathbf{x}_{i,j}
# + 2\sum_{\text{edge}} \mathbf{x} + \sum_{\text{diag}} \mathbf{x}}{16}$$
#
# Trivially cheap. It smooths towards a Cartesian mesh — and on a mesh that is far from
# Cartesian it averages across logical directions that are nowhere near perpendicular, and
# can push nodes past one another. Notebook `17` §7b measured it tangling a perfectly valid
# mesh in a single pass.
#
# **Winslow (elliptic).** Solve the inverted Laplace equations for $x(\xi,\eta)$ and
# $y(\xi,\eta)$, so the smoothing is weighted by the mesh's own metric:
#
# $$\mathbf{x}_{i,j} \leftarrow \frac{1}{2(\alpha + \gamma)}
# \Big[\alpha\left(\mathbf{x}_{i,j+1} + \mathbf{x}_{i,j-1}\right)
# + \gamma\left(\mathbf{x}_{i+1,j} + \mathbf{x}_{i-1,j}\right)
# - \tfrac{\beta}{2}\left(\mathbf{x}_{i+1,j+1} - \mathbf{x}_{i-1,j+1}
# + \mathbf{x}_{i-1,j-1} - \mathbf{x}_{i+1,j-1}\right)\Big]$$
#
# with $\alpha = x_\xi^2 + y_\xi^2$, $\beta = x_\xi x_\eta + y_\xi y_\eta$,
# $\gamma = x_\eta^2 + y_\eta^2$. About twice the arithmetic, and it respects the geometry
# it is given.
#
# **Condition number minimisation.** Treat the mesh quality measure of `17` §2 as an
# objective function of all $2N$ node coordinates and minimise it numerically. The most
# robust and by far the most expensive; it is what Kuchařík's `rezone.m` does with
# `fminunc`.
#
# A real ALE code does not rezone to the *best* mesh each cycle — it takes a small step
# towards a better one, so that the mesh stays close to Lagrangian where it can and the
# remap has little to do.
#
# ### Reconstruction: what is in a cell?
#
# A cell average $\bar g_c$ is one number. To integrate it over a region that is only
# *part* of the cell — which is what a remap does — we need a function. Build a linear one:
#
# $$g(x) \approx \bar g_c + s_c\,(x - x_c)$$
#
# The slope $s_c$ can come from a central difference of neighbouring averages, from a
# least-squares fit over a wider patch, or be set to zero (piecewise constant). §6 measures
# what each choice is worth.
#
# ### Limiting: Barth-Jespersen
#
# An unlimited linear reconstruction overshoots near an extremum, so the remap creates
# values that were not in the data. Once is harmless; a thousand times is how a positive
# density becomes negative. The **Barth-Jespersen** limiter scales each slope by the
# largest $\psi_c \le 1$ for which the reconstruction, evaluated at every node of the cell,
# stays inside the min and max of the cell's own neighbourhood:
#
# $$\psi_c = \min_{\text{nodes}} \begin{cases}
# \min\!\left(1, \dfrac{g^{\max}_c - \bar g_c}{g(\mathbf{x}_n) - \bar g_c}\right)
#   & g(\mathbf{x}_n) > \bar g_c \\[8pt]
# \min\!\left(1, \dfrac{g^{\min}_c - \bar g_c}{g(\mathbf{x}_n) - \bar g_c}\right)
#   & g(\mathbf{x}_n) < \bar g_c \\[4pt]
# 1 & \text{otherwise}
# \end{cases}$$
#
# This is the unstructured-mesh counterpart of the flux limiters of `13`: same purpose, same
# trade-off, stated in terms of nodes rather than faces.
#
# ### Remap: two ways to integrate the same thing
#
# The new cell's mass is the integral of the old reconstruction over the new cell. Written
# two ways:
#
# **Intersection-based.** Integrate over the geometric overlap of the new cell with each old
# cell it touches:
#
# $$m_c^{\text{new}} = \sum_{c'} \int_{c^{\text{new}} \cap\, c'} g_{c'}(x)\,\mathrm{d}x$$
#
# Exact, and robust for arbitrarily large mesh motion. Expensive: in 2D every pair of
# candidate polygons has to be clipped against the other.
#
# **Swept-region.** Treat the region each *face* sweeps as it moves as a flux, and update
# the cell as in any finite volume scheme:
#
# $$m_c^{\text{new}} = m_c^{\text{old}} + F_{c+1/2} - F_{c-1/2},
# \qquad F = \int_{\text{swept}} g_{\text{donor}}(x)\,\mathrm{d}x$$
#
# Cheap — in 2D the swept region is one quadrilateral per face, no clipping — and
# conservative by construction, since the same swept mass leaves one cell and enters its
# neighbour. It is only *accurate* while a face sweeps less than one cell, because the donor
# is chosen from a single neighbour. §7 measures exactly what that costs when violated.
#
# In 1D, for sub-cell motion, the two are **algebraically identical** — §5 confirms that to
# round-off. They diverge in 2D, where swept regions do not tile the overlap region, and in
# 1D once the motion exceeds a cell.
#
# Production codes often use a **hybrid**: intersections near material interfaces where
# robustness matters, swept regions in pure material where it does not.

# %% [markdown]
# ## 3. The core algorithm
#
# ```python
# xc = 0.5 * (xn[:-1] + xn[1:])
# sc = reconstruct_slopes(xc, gc, "diff")      # a slope per cell
# sc = barth_jespersen(xn, xc, gc, sc)         # scaled down near extrema
#
# for i in range(n):                            # intersection-based
#     for ii in range(max(i - 1, 0), min(i + 1, n - 1) + 1):
#         xl, xr = max(xn_new[i], xn[ii]), min(xn_new[i + 1], xn[ii + 1])
#         if xl < xr:
#             mc_new[i] += (gc[ii] - xc[ii] * sc[ii]) * (xr - xl) \
#                          + sc[ii] * (xr**2 - xl**2) / 2
#
# gc_new = mc_new / np.diff(xn_new)
# ```
#
# The integrals of $1$ and $x$ over the overlap are all that is needed, because the
# reconstruction is linear. Nothing is approximated here except the reconstruction itself.

# %% [markdown]
# ## 4. Minimal example: reconstruction, limited and not

# %%
n = 21
xn = np.linspace(0.0, 1.0, n + 1)
xc = 0.5 * (xn[:-1] + xn[1:])

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, fname in zip(axes, ("linear", "sine", "jump")):
    fn = TEST_FUNCTIONS[fname]
    gc = cell_averages(fn, xn)
    sc = reconstruct_slopes(xc, gc, "diff")
    sl = barth_jespersen(xn, xc, gc, sc)
    xa = np.linspace(0.0, 1.0, 1000)
    ax.plot(xa, fn(xa), color="0.7", lw=3, label="exact")
    ax.plot(xc, gc, "ro", ms=4, label="cell averages")
    for i in range(n):
        for slopes, style, lbl in ((sc, "b-", "unlimited"), (sl, "g-", "limited")):
            ax.plot([xn[i], xn[i + 1]],
                    [eval_reconstruction(xc, gc, slopes, i, xn[i]),
                     eval_reconstruction(xc, gc, slopes, i, xn[i + 1])],
                    style, lw=1.4, label=lbl if i == 0 else None)
    ax.set(title=f"{fname}", xlabel="x")
axes[0].legend(fontsize=8)
fig.suptitle("Piecewise linear reconstruction from cell averages, 21 cells")
fig.tight_layout()
plt.show()

print(f"{'field':8s} {'unlimited min':>14s} {'limited min':>12s} {'true min':>10s}"
      f"{'  |  unlimited max':>18s} {'limited max':>12s} {'true max':>10s}")
for fname in ("linear", "sine", "jump"):
    fn = TEST_FUNCTIONS[fname]
    gc = cell_averages(fn, xn)
    sc = reconstruct_slopes(xc, gc, "diff")
    sl = barth_jespersen(xn, xc, gc, sc)
    vals = {}
    for key, slopes in (("u", sc), ("l", sl)):
        pts = [eval_reconstruction(xc, gc, slopes, i, xe)
               for i in range(n) for xe in (xn[i], xn[i + 1])]
        vals[key] = (min(pts), max(pts))
    true = (float(np.min(fn(np.linspace(0, 1, 2001)))),
            float(np.max(fn(np.linspace(0, 1, 2001)))))
    print(f"{fname:8s} {vals['u'][0]:14.4f} {vals['l'][0]:12.4f} {true[0]:10.4f}"
          f"{vals['u'][1]:18.4f} {vals['l'][1]:12.4f} {true[1]:10.4f}")

# %% [markdown]
# On the jump the unlimited reconstruction reaches **0.7970**, 20% below the field's true
# minimum of 1.0, and **2.0619**, above its true maximum of 2.0. The limiter flattens the
# slope wherever that would happen, so the reconstruction stays inside $[1, 2]$ exactly — at
# the cost of being piecewise constant precisely where the interesting feature is.
#
# Note the limiter is not free even on the smooth fields: on the linear field it returns the
# range $[1.0476, 2.9524]$ instead of the correct $[1, 3]$, because it clips the slopes of
# the two boundary cells where there is no neighbourhood to compare against.
#
# ## 5. Cyclic remap: the test that matters
#
# A single remap is easy to get right. The real question is what happens after a few hundred.
# `rezone_tensor` squeezes the mesh towards one end and brings it back, returning to uniform
# at the end of each cycle — so after a whole period the mesh is *exactly* the one it started
# on, and any error left in the field is purely the remap's fault.

# %%
NITER = 200
print(f"{'field':8s} {'method':13s} {'limiter':8s} {'L1':>11s} {'Linf':>11s} "
      f"{'mass drift':>12s} {'min':>10s}")
for fname in ("linear", "sine", "jump"):
    fn = TEST_FUNCTIONS[fname]
    for method in ("intersection", "swept"):
        for limit in (True, False):
            mesh = np.linspace(0.0, 1.0, 102)
            gc = cell_averages(fn, mesh)
            mass0 = float(np.sum(gc * np.diff(mesh)))
            for it in range(1, NITER + 1):
                new = rezone_tensor(mesh, it / NITER)
                gc = remap_1d(mesh, gc, new, method=method, limit=limit)
                mesh = new
            e = remap_errors(mesh, gc, fn)
            print(f"{fname:8s} {method:13s} {str(limit):8s} {e['L1']:11.3e} "
                  f"{e['Linf']:11.3e} {e['mass'] - mass0:+12.2e} {gc.min():10.6f}")

# %% [markdown]
# Four things in that table, in order of importance.
#
# **Mass is conserved to round-off in every single row** — the largest drift is
# $7\times10^{-15}$ after 200 remaps. That is not tuning; it is what "conservative remap"
# means. Both formulations get it for the same structural reason the flux form of `13` did:
# whatever leaves one cell enters another.
#
# **Intersection and swept give bit-identical results.** In 1D, with the mesh moving less
# than a cell per step, they are the same algebra written differently. §7b separates them.
#
# **On the linear field, unlimited is exact** — $L_1 \approx 3\times10^{-15}$. A linear
# reconstruction reproduces a linear field perfectly, so a linear field survives 200 remaps
# untouched. The limiter, meanwhile, scores $1.7\times10^{-4}$ on the same field: it has
# clipped slopes at the two boundary cells, for nothing.
#
# **The limiter's trade-off, measured.** On the smooth sine it is **33 times worse**
# ($8.3\times10^{-4}$ against $2.5\times10^{-5}$). On the jump it is *better*
# ($7.8\times10^{-3}$ against $1.0\times10^{-2}$) and, more importantly, its minimum is
# exactly **1.000000** where the unlimited version has drifted down to **0.9533** — a 4.7%
# undershoot of a field whose true minimum is 1. In a hydrocode that column is density, and
# that is the difference between a run and a crash.

# %% [markdown]
# ## 6. Order of accuracy, and what it depends on

# %%
def wiggle(mesh, amp=0.3):
    """Displace interior nodes by amp cell widths - mesh-proportional, as in a real cycle."""
    out = mesh + amp * np.diff(mesh).mean() * np.sin(2.0 * np.pi * mesh)
    out[0], out[-1] = mesh[0], mesh[-1]
    return out


variants = (("const", False), ("diff", False), ("diff", True), ("ls", False))
names = ("piecewise const", "linear (diff)", "linear + limiter", "linear (lsq)")
print(f"{'cells':>7s} " + "".join(f"{v:>18s}" for v in names))
prev = None
for cells in (25, 50, 100, 200, 400, 800):
    mesh = np.linspace(0.0, 1.0, cells + 1)
    gc = cell_averages(TEST_FUNCTIONS["sine"], mesh)
    new = wiggle(mesh)
    row = [remap_errors(new, remap_1d(mesh, gc, new, recon=r, limit=l),
                        TEST_FUNCTIONS["sine"])["L1"] for r, l in variants]
    line = f"{cells:7d} " + "".join(f"{v:18.3e}" for v in row)
    if prev:
        line += "\n        " + "".join(f"{f'order {np.log2(p / v):5.2f}':>18s}"
                                       for p, v in zip(prev, row))
    print(line)
    prev = row

# %% [markdown]
# Two results, and the second is the subtle one.
#
# **Linear reconstruction buys exactly one order over constant**: 2.00 against 3.00,
# consistently, and a factor of 2,000 in absolute error at 800 cells. The limiter keeps the
# order (3.00) and costs a factor of about 15 in the constant — much as the flux limiters of
# `13` did. Its order estimate is erratic on coarse meshes (5.80, then $-0.77$) because the
# limiter switches on and off as the sine's extrema fall differently relative to the cells;
# that is a real property of any non-differentiable limiter, not noise.
#
# **Those orders are one higher than the reconstruction's own.** A piecewise constant
# reconstruction is first-order accurate, not second. The extra order comes from the
# *displacement*: the error of one remap is $\mathcal{O}(\delta \cdot \Delta x^{q})$, where
# $\delta$ is how far the mesh moved, and here $\delta$ is held at $0.3\,\Delta x$ — so it
# shrinks with the mesh too.
#
# That is exactly the regime a real ALE code runs in, and it is why ALE remapping is better
# than its reconstruction order suggests. Measure the same thing with a *fixed* physical
# displacement and you get 1 and 2 instead. State which you mean.

# %% [markdown]
# ## 7. Failure modes
#
# ### 7a. Error accumulation: how bad does a thousand remaps get?
#
# Each remap is a small diffusion. Run the cycle of §5 for several whole periods and watch.

# %%
print(f"{'cycles':>8s} {'periods':>8s} {'L1 limited':>13s} {'L1 unlimited':>14s} "
      f"{'min lim':>10s} {'min unlim':>11s} {'mass drift':>12s}")
for periods in (1, 2, 4, 8):
    total = 200 * periods
    out = {}
    for limit in (True, False):
        mesh = np.linspace(0.0, 1.0, 102)
        gc = cell_averages(TEST_FUNCTIONS["jump"], mesh)
        mass0 = float(np.sum(gc * np.diff(mesh)))
        for it in range(1, total + 1):
            new = rezone_tensor(mesh, (it % 200) / 200)
            gc = remap_1d(mesh, gc, new, limit=limit)
            mesh = new
        e = remap_errors(mesh, gc, TEST_FUNCTIONS["jump"])
        out[limit] = (e["L1"], gc.min(), e["mass"] - mass0)
    print(f"{total:8d} {periods:8d} {out[True][0]:13.4e} {out[False][0]:14.4e} "
          f"{out[True][1]:10.6f} {out[False][1]:11.6f} {out[True][2]:+12.2e}")

# %% [markdown]
# The error grows as roughly $N_{\text{cycles}}^{0.30}$ — a factor 1.9 for eight times the
# cycles, not a factor of eight. Remap error accumulates **diffusively**, not linearly,
# because each remap smooths a field that is already smoothed. That is the single fact that
# makes ALE viable: if the error grew linearly in the cycle count, no long run would be
# possible.
#
# Mass drift grows from $7\times10^{-15}$ to $2\times10^{-14}$ over 1,600 remaps — about
# $10^{-17}$ per cycle, which is pure floating point.
#
# And the limiter holds the minimum at exactly 1.000000 over all 1,600 remaps, while the
# unlimited version sits around 0.949 and stays there.
#
# ### 7b. Move the mesh too far and both methods fail — differently
#
# The $\pm 1$ cell search patch of §3 is what every production code uses. It is correct
# only while the mesh moves less than that.

# %%
mesh = np.linspace(0.0, 1.0, 51)
gc = cell_averages(TEST_FUNCTIONS["sine"], mesh)
mass0 = float(np.sum(gc * np.diff(mesh)))
new = rezone_tensor(mesh, 0.25)                       # a deliberately huge displacement
print(f"max node displacement = {np.max(np.abs(new - mesh)) / np.min(np.diff(mesh)):.1f} "
      f"cell widths   (true field range [1, 3], exact mass {mass0:.6f})")
print(f"{'method':14s} {'patch':>6s} {'mass':>10s} {'mass error':>12s} {'min':>9s} {'max':>9s}")
for method, patch in (("intersection", 1), ("intersection", 2), ("intersection", 5),
                      ("intersection", 50), ("swept", 1)):
    g2 = remap_1d(mesh, gc, new, method=method, patch=patch)
    m = float(np.sum(g2 * np.diff(new)))
    print(f"{method:14s} {patch:6d} {m:10.6f} {m - mass0:+12.3e} "
          f"{g2.min():9.4f} {g2.max():9.4f}")

# %% [markdown]
# Two completely different failures from the same cause:
#
# **Intersection-based with patch 1 loses 91% of the mass** — 0.176 of the correct 2.000.
# The overlaps it never looked for simply do not contribute. This is a loud failure: a
# conservation monitor catches it on the first cycle. Widen the patch and it recovers
# exactly, which is the right fix and costs a search.
#
# **Swept-region conserves mass perfectly — and is wrong.** Mass 2.000000, drift $10^{-16}$,
# and yet it returns a minimum of 0.917 and a maximum of 3.13 for a field whose true range
# is $[1, 3]$. It invented values outside the data while conserving their sum, because each
# face took its entire swept mass from one donor cell that did not contain all of it.
#
# This is a **silent** failure, and it is the more dangerous of the two. Conservation
# monitors pass. The same lesson as `13` §7, from the other direction: conservation is a
# structural guarantee and tells you nothing about accuracy.
#
# ### 7c. The cheap rezoner tangles meshes
#
# Notebook `17` §7b showed this on the arrowhead mesh. Here is the same comparison across
# the standard test meshes, with the orthogonality measure that explains *why*.

# %%
cases = (("ring 20x50", grid_ring(20, 50)), ("random 21x21", grid_random(21, 21, amp=0.3)),
         ("kershaw 49x49", grid_kershaw(49, 49)), ("arrowhead 51x21", grid_arrowhead(51, 21)))
print(f"{'mesh':16s} {'start CN':>10s} {'start orth':>11s}   "
      f"{'Laplace CN':>12s} {'orth':>7s} {'inv':>5s}   {'Winslow CN':>12s} {'orth':>7s} {'inv':>5s}")
for name, (gx, gy) in cases:
    row = [mesh_condition(gx, gy), orthogonality(gx, gy)]
    for smoother in (rezone_laplace_2d, rezone_winslow_2d):
        sx, sy = gx.copy(), gy.copy()
        for _ in range(20):
            sx, sy = smoother(sx, sy)
        row += [mesh_condition(sx, sy), orthogonality(sx, sy),
                int((cell_volumes(from_logical(sx, sy)) <= 0).sum())]
    print(f"{name:16s} {row[0]:10.2f} {row[1]:11.4f}   {row[2]:12.2e} {row[3]:7.4f} "
          f"{row[4]:5d}   {row[5]:12.2f} {row[6]:7.4f} {row[7]:5d}")

# %% [markdown]
# On the three near-Cartesian meshes both smoothers improve things and neither inverts a
# cell. On the **arrowhead** — valid, but strongly skewed — twenty Laplace passes drive the
# condition number to $\sim 10^{6}$ and invert 8 cells; Winslow improves it monotonically
# and inverts none.
#
# The orthogonality column shows the mechanism. On the ring mesh, which starts perfectly
# orthogonal in its own polar coordinates, Laplace smoothing degrades $\langle|\cos\theta|
# \rangle$ from 0.0000 to about 0.009 while Winslow holds it near 0.004 — **twice as good**.
# Laplace averages in $x$ and $y$; Winslow averages along the mesh's own directions. Where
# those coincide the two agree, and where they do not, only one of them is doing something
# sensible.
#
# ### 7d. The remap destroys the exact energy conservation of `18`
#
# This one costs something real and there is no way around it. §8 measures it.

# %% [markdown]
# ## 8. The full ALE cycle, and what each half costs
#
# Lagrangian step, then pull the nodes a fraction `blend` of the way back towards uniform,
# then remap the conserved densities. Cell quantities ($\rho$, $\rho\varepsilon$) remap on
# the cells; momentum remaps on the **dual** mesh, whose nodes are the cell centres, because
# velocity lives on the nodes.

# %%
def ale_cycle(state, dt, blend, **bc):
    """One ALE cycle: Lagrangian step, partial rezone towards uniform, conservative remap."""
    st = lagrangian_step(state, GAMMA, dt, **bc)
    if blend <= 0.0:
        return st                                      # pure Lagrangian
    x_old = st.x
    x_new = (1.0 - blend) * x_old + blend * np.linspace(x_old[0], x_old[-1], len(x_old))

    rho_new = remap_1d(x_old, st.rho, x_new)            # mass density
    rhoe_new = remap_1d(x_old, st.rho * st.ei, x_new)   # internal energy density

    # momentum lives on the nodes -> remap it on the dual mesh
    xd_old = np.concatenate(([x_old[0]], 0.5 * (x_old[:-1] + x_old[1:]), [x_old[-1]]))
    xd_new = np.concatenate(([x_new[0]], 0.5 * (x_new[:-1] + x_new[1:]), [x_new[-1]]))
    mom_new = remap_1d(xd_old, st.mn / np.diff(xd_old) * st.u, xd_new)

    mc_new = rho_new * np.diff(x_new)
    mn_new = np.zeros(len(x_new))
    mn_new[1:-1] = 0.5 * (mc_new[:-1] + mc_new[1:])
    mn_new[0], mn_new[-1] = 0.5 * mc_new[0], 0.5 * mc_new[-1]
    return LagrangianState(x=x_new, u=mom_new * np.diff(xd_new) / mn_new, mn=mn_new,
                           rho=rho_new, ei=rhoe_new / rho_new, mc=mc_new)


def run_ale(nx, blend, t_end, courant=0.25, **bc):
    st, _ = lagrangian_init("sod", nx, GAMMA)
    if bc:
        st.u[:] = 0.0                                   # closed box needs a state at rest
    e0, m0, vmin = st.total_energy(), st.mc.sum(), st.volumes.min()
    dt, t, k = 1e-6, 0.0, 0
    while t < t_end:
        dt = min(lagrangian_timestep(st, GAMMA, courant, dt), t_end - t)
        st = ale_cycle(st, dt, blend, **bc)
        vmin = min(vmin, st.volumes.min())
        t += dt
        k += 1
    return st, k, vmin, st.total_energy() / e0 - 1.0, st.mc.sum() / m0 - 1.0


print("Sod, 200 cells, t = 0.2, free ends:  mesh health and accuracy vs rezoning strength")
print(f"{'blend':>7s} {'steps':>7s} {'L1 (rho)':>11s} {'min V / V0':>11s} {'V ratio':>9s} "
      f"{'mass drift':>12s}")
for blend in (0.0, 0.05, 0.2, 0.5, 1.0):
    st, k, vmin, _, mdrift = run_ale(200, blend, 0.2)
    c = st.centres
    ref = exact_solution("sod", c, 0.2, GAMMA)[0]
    m = (c > 0.05) & (c < 0.95)
    print(f"{blend:7.2f} {k:7d} "
          f"{float(np.sum(np.abs(st.rho[m] - ref[m]) * st.volumes[m])):11.4e} "
          f"{vmin * 200:11.4f} {st.volumes.max() / st.volumes.min():9.3f} {mdrift:+12.2e}")

print("\nALE convergence on Sod, blend = 1 (fully uniform mesh)")
print(f"{'cells':>7s} {'L1 ALE':>11s} {'order':>7s}   {'L1 Lagrangian':>14s} {'order':>7s}")
prev_a = prev_l = None
for nx in (100, 200, 400, 800):
    row = []
    for blend in (1.0, 0.0):
        sa = run_ale(nx, blend, 0.2)[0]
        c = sa.centres
        ref = exact_solution("sod", c, 0.2, GAMMA)[0]
        m = (c > 0.05) & (c < 0.95)
        row.append(float(np.sum(np.abs(sa.rho[m] - ref[m]) * sa.volumes[m])))
    oa = "" if prev_a is None else f"{np.log2(prev_a / row[0]):7.3f}"
    ol = "" if prev_l is None else f"{np.log2(prev_l / row[1]):7.3f}"
    print(f"{nx:7d} {row[0]:11.4e} {oa:>7s}   {row[1]:14.4e} {ol:>7s}")
    prev_a, prev_l = row

print("\nclosed box, t = 0.15:  the remap's own energy error, isolated from the boundary")
print(f"{'blend':>7s} {'steps':>7s} {'min V / V0':>11s} {'energy drift':>14s} {'mass drift':>12s}")
for blend in (0.0, 0.05, 0.2, 0.5, 1.0):
    st, k, vmin, edrift, mdrift = run_ale(200, blend, 0.15,
                                          left_bc="wall", right_bc="wall")
    print(f"{blend:7.2f} {k:7d} {vmin * 200:11.4f} {edrift:+14.3e} {mdrift:+12.2e}")

# %% [markdown]
# **What rezoning buys.** At `blend = 0` the mesh ends with a 4.8:1 spread in cell volume
# and its smallest cell at 36% of the original. A mere **5%** pull towards uniform cuts that
# spread to 1.69:1 and lifts the smallest cell to 51% — most of the mesh protection, for
# almost none of the remapping.
#
# **What it costs — accuracy.** Pure Lagrangian scores $2.70\times10^{-3}$; every ALE
# variant is worse, $3.7$–$4.0\times10^{-3}$. Each remap is a diffusion and the solution
# pays for it. The cost is remarkably flat in `blend`, though: remapping *a lot* is barely
# worse than remapping *a little*, so there is no reason to be stingy once you have decided
# to remap at all.
#
# **What it costs — energy conservation.** This is the serious one:
#
# | | energy drift |
# |---|---|
# | pure Lagrangian (`blend = 0`) | $+2.2\times10^{-16}$ |
# | ALE, 5% rezone | $+1.7\times10^{-4}$ |
# | ALE, full rezone | $+3.1\times10^{-5}$ |
#
# **Twelve orders of magnitude**, lost the moment any remapping happens at all. The
# compatible discretisation of `18` §2 made total energy an algebraic identity; the remap is
# a separate operation that knows nothing about that identity. It conserves mass, momentum
# and internal energy — each exactly — and total energy is *kinetic* plus internal, which is
# quadratic in the velocity. Remapping momentum conservatively does not remap
# $\tfrac{1}{2}mu^2$ conservatively, because a conservative transfer of a linear quantity is
# not a conservative transfer of its square.
#
# This is a known, published difficulty rather than a bug in this notebook — Bailey, Berndt,
# Kuchařík and Shashkov (2010) is about precisely this nonlinearity, and getting velocity
# remap right is one of the live research questions in the field.
#
# ### Comparison
#
# | | Eulerian (`16`) | Lagrangian (`18`) | **ALE (here)** |
# |---|---|---|---|
# | Mesh | fixed | follows the fluid | **follows the fluid, corrected** |
# | Mass | exact | an identity | **exact** |
# | Total energy | approximate | **exact** | approximate ($10^{-4}$) |
# | Contact discontinuities | smear every step | **never smear** | smear slowly |
# | $L_1$ on Sod, 200 cells | $1.11\times10^{-2}$ | $\mathbf{2.70\times10^{-3}}$ | $3.71\times10^{-3}$ |
# | Order on Sod | ~0.6 | **~1.0** | ~0.8 |
# | Survives large deformation | **yes** | no | **yes** |
# | Cost per step | 1 flux pass | 6 array ops | Lagrangian **+ 3 remaps** |
#
# The row to notice: at 200 cells, **ALE on a fully uniform mesh beats the Eulerian HLLC
# scheme on the same mesh by a factor of three** — $3.71\times10^{-3}$ against
# $1.11\times10^{-2}$. Same mesh, same resolution, same physics. A Lagrangian step followed
# by a conservative remap is simply a more accurate way to move material across a cell
# boundary than evaluating a Riemann flux through it.
#
# That result is the reason ALE exists as a method rather than as a repair strategy.

# %% [markdown]
# ## 9. Exercises
#
# 1. §8 remaps momentum conservatively and loses total energy at $10^{-4}$. Try instead
#    remapping the *kinetic energy density* conservatively and deriving the velocity from
#    it. Total energy should now be conserved — what breaks instead, and is the trade
#    worth it?
# 2. Implement the hybrid remap of §2: intersections within two cells of a flagged
#    interface, swept regions elsewhere. Measure the cost against pure intersections and the
#    error against pure swept, using the jump field of §5.
# 3. The rezoner in §8 pulls towards a uniform mesh regardless of the solution. Write one
#    that pulls towards *equal mass per cell* instead, and one that refines where
#    $|\nabla\rho|$ is large. Which gives the lower error on Sod at fixed cell count?
# 4. Barth-Jespersen limits at the cell's nodes. The alternative — limiting at the
#    quadrature points of the overlap region — is less restrictive. Implement it and see
#    whether it recovers any of the 33x the limiter cost on smooth data in §5, while still
#    holding the minimum at exactly 1 in §7a.
#
# ## 10. References
#
# - Kuchařík, *Fluid Simulations of Laser-Produced Plasmas* (`refs/PF2/main.pdf`) — the ALE
#   cycle, rezoning strategies, reconstruction, and both remap formulations.
# - Hirt, Amsden, Cook, *An arbitrary Lagrangian-Eulerian computing method for all flow
#   speeds*, J. Comput. Phys. 14 (1974) 227 — the original ALE paper.
# - Barth, Jespersen, *The design and application of upwind schemes on unstructured meshes*,
#   AIAA paper 89-0366 (1989) — the limiter of §2.
# - Winslow, *Numerical solution of the quasilinear Poisson equation in a nonuniform
#   triangle mesh*, J. Comput. Phys. 1 (1966) 149 — the smoother of §2 and §7c.
# - Knupp, Margolin, Shashkov, *Reference Jacobian optimization-based rezone strategies for
#   arbitrary Lagrangian Eulerian methods*, J. Comput. Phys. 176 (2002) 93.
# - Kuchařík, Shashkov, Wendroff, *An efficient linearity-and-bound-preserving remapping
#   method*, J. Comput. Phys. 188 (2003) 462 — the properties §5 and §7a measure.
# - Bailey, Berndt, Kuchařík, Shashkov, *Reduced-dissipation remapping of velocity in
#   staggered ALE hydrodynamics*, J. Comput. Appl. Math. 233 (2010) 3148 — the energy
#   problem of §8.
# - Reference implementations: `refs/PF2/remap.m`, `refs/PF2/reconstruct.m`,
#   `refs/PF2/rezone.m`.
# - Implementation: `shared/cfphys/hydro/ale.py`.
