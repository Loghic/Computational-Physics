# %% [markdown]
# # 27 — Cell-centred Lagrangian hydrodynamics
#
# **What this is for.** Notebook `18` solved the Euler equations on a moving mesh with a
# **staggered** discretisation: velocity on the nodes, thermodynamics in the cells. That is
# one of the two families named in the state-exam question, and this notebook is the other.
#
# **Cell-centred** hydrodynamics (CCH) refuses the staggering. Density, velocity and energy
# all live at the cell centre; there are no nodal masses and no dual mesh. That immediately
# creates a problem: the mesh still has to move, and nothing at a node knows how fast. The
# answer defines the method — solve a **Riemann problem at each node**, between the cells
# surrounding it, and move the node at the velocity it returns.
#
# Two consequences follow, and both are measurable:
#
# - The conserved variable becomes **total** specific energy $E = \varepsilon + u^2/2$, and
#   the update is in flux form. So total energy conservation is a telescoping sum, exactly as
#   in notebook `13` — *not* the compatibility argument of `18` §2. Internal energy is then
#   *recovered* as $\varepsilon = E - u^2/2$.
# - The nodal Riemann solver is dissipative in its own right, so **no artificial viscosity is
#   needed at all.** Notebook `18` §7b showed the staggered scheme crashing outright with
#   $q = 0$; this one runs every test problem in the collection without any.
#
# That sounds like a straight win and it is not. §7a measures the bill: the dissipation is
# built into the flux and cannot be switched off, so it acts in the smooth regions where
# nothing wanted dissipating. The error ratio against `18` runs monotonically from **0.9× at
# the shock** (CCH wins) to **7× in the rarefaction fan** (CCH loses badly).
#
# **Read before:** `18_lagrangian_hydro` (the staggered scheme, compatibility, artificial
# viscosity — this notebook is a point-by-point comparison against it), `16_euler_equations`
# §2–§3 (Riemann problems and approximate solvers, which is what the nodal solver is).
# **Next:** `19_ale_remap` applies to both families; the rezone-and-remap machinery there does
# not care which Lagrangian scheme produced the deformed mesh.

# %%
import numpy as np
import matplotlib.pyplot as plt

from cfphys.hydro import (CellCentredState, LagrangianState, acoustic_nodal_solver,
                          cch_init, cch_solve, cch_step, cch_timestep, exact_solution,
                          lagrangian_init, lagrangian_solve, star_pressure)
from cfphys.util import use_style

use_style()
GAMMA = 1.4

# %% [markdown]
# ## 2. Theory
#
# ### The layout, and the problem it creates
#
# ```
#   nodes:   x_0      x_1      x_2          only coordinates    (nx+1)
#            |--------|--------|-------
#   cells:       c_0      c_1               rho, u, eps, m      (nx)
# ```
#
# Compare `18` §2, where $u$ and $m_n$ sat on the nodes. Here the nodes carry nothing but a
# position — which is tidier, and leaves the mesh motion undetermined. Averaging the two
# adjacent cell velocities would be the obvious guess; it is also unstable and
# non-conservative, because it is an interpolation rather than a solution of anything.
#
# ### The nodal solver
#
# Treat each node as a little Riemann problem between the cell on its left and the cell on
# its right. The **acoustic** (Dukowicz) solver linearises about each side's own state using
# the impedance $z = \rho c_s$, and matches the two acoustic characteristics meeting at the
# node:
#
# $$p^* + z_L u^* = p_L + z_L u_L \qquad\text{(left-running)}$$
# $$p^* - z_R u^* = p_R - z_R u_R \qquad\text{(right-running)}$$
#
# Solving the pair gives both unknowns with no iteration:
#
# $$u^* = \frac{p_L - p_R + z_L u_L + z_R u_R}{z_L + z_R},
# \qquad
# p^* = \frac{z_R p_L + z_L p_R + z_L z_R (u_L - u_R)}{z_L + z_R}$$
#
# $u^*$ moves the node; $p^*$ is the force and the work it does on the two cells either
# side. Note the structure of $u^*$: it is an impedance-weighted average of the two
# velocities, *plus* a term driven by the pressure difference. The second term is what makes
# it a solver rather than an interpolation, and it is the source of the dissipation in §7a.
#
# ### The update: total energy, in flux form
#
# For cell $c$ between nodes $c$ and $c+1$:
#
# $$m_c\,\frac{u_c^{n+1} - u_c^n}{\Delta t} = -\left(p^*_{c+1} - p^*_c\right)$$
#
# $$m_c\,\frac{E_c^{n+1} - E_c^n}{\Delta t}
# = -\left(p^*_{c+1}u^*_{c+1} - p^*_c u^*_c\right),
# \qquad E = \varepsilon + \tfrac{1}{2}u^2$$
#
# $$x_i^{n+1} = x_i^n + \Delta t\, u^*_i, \qquad \rho_c = m_c / V_c,
# \qquad \varepsilon_c = E_c - \tfrac{1}{2}u_c^2$$
#
# **This is the whole structural difference from `18`.** Summing the energy equation over
# all cells leaves only the two boundary terms — the interior $p^*u^*$ cancel in pairs. Total
# energy conservation is therefore the same telescoping argument that made finite volumes
# conservative in `13` §2, and it holds for any timestep without needing the three choices to
# line up as they did in `18` §2.
#
# The price is the last line. Internal energy is not evolved; it is **recovered** by
# subtracting the kinetic part. §7b examines how dangerous that is.
#
# ### Why anybody does this
#
# In 1D the staggered scheme is simpler and, as §6 shows, more accurate. The argument for CCH
# is entirely about **two dimensions**:
#
# - A staggered scheme needs a **dual mesh** to carry nodal masses — the median mesh around
#   each node. On an unstructured polygonal mesh (`17`) that is awkward to build and worse to
#   maintain as the mesh deforms. CCH needs no dual mesh at all.
# - All variables live in one place, so there is one set of cell geometry to update rather
#   than two.
# - The method extends to unstructured cells without reformulation, because the nodal solver
#   is a local statement at a vertex.
#
# The cost is that the 2D nodal solver is genuinely hard: several cells meet at one vertex and
# their Riemann problems must be reconciled into a single velocity, subject to momentum and
# energy conservation. That is the substance of the **GLACE** (Després & Mazeran) and
# **EUCCLHYD** (Maire et al.) schemes, and it is why the method arrived forty years after the
# staggered one.
#
# ### Timestep
#
# The same acoustic CFL as `18`, on $|u| + c_s$ rather than $c_s$ alone, with the same cap on
# growth. No viscous stability limit, because there is no artificial viscosity — which
# removes the failure mode of `18` §7b where $q \times 4$ crashed at Courant 0.25.

# %% [markdown]
# ## 3. The core algorithm
#
# ```python
# p = (gamma - 1) * rho * ei
# u_star, p_star = acoustic_nodal_solver(rho, u, p, cs)       # a Riemann solve per node
#
# u_new = u - dt / mc * (p_star[1:] - p_star[:-1])            # momentum, flux form
# E_new = (ei + 0.5 * u**2) \
#         - dt / mc * (p_star[1:] * u_star[1:]
#                      - p_star[:-1] * u_star[:-1])           # TOTAL energy, flux form
#
# x_new   = x + dt * u_star                                   # the mesh moves at u*
# rho_new = mc / np.diff(x_new)                               # geometry, as in 18
# ei_new  = E_new - 0.5 * u_new**2                            # the recovery step
# ```
#
# Six lines again, and no `kuropatenko` call anywhere. Compare `18` §3 line by line: the
# momentum equation is the same shape with $p^*$ in place of $p + q$; the energy equation
# evolves a different variable; and there is one extra line at the end.

# %%
rho_demo = np.array([1.0, 0.125])
u_demo = np.array([0.0, 0.0])
p_demo = np.array([1.0, 0.1])
cs_demo = np.sqrt(GAMMA * p_demo / rho_demo)
u_s, p_s = acoustic_nodal_solver(rho_demo, u_demo, p_demo, cs_demo)
ps_exact, us_exact = star_pressure((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), GAMMA)
print("the nodal solver at a single Sod interface, against the exact Riemann solution")
print(f"  acoustic solver:  u* = {u_s[1]:.5f}   p* = {p_s[1]:.5f}")
print(f"  exact (`16` §3):  u* = {us_exact:.5f}   p* = {ps_exact:.5f}")
print(f"  error:            u* {abs(u_s[1] / us_exact - 1) * 100:.1f}%        "
      f"p* {abs(p_s[1] / ps_exact - 1) * 100:.1f}%")

# %% [markdown]
# The acoustic solver is a **linearisation**, and on a jump this strong it is **26% out in
# $u^*$ and 37% out in $p^*$**. That is acceptable because it is applied every step to states
# that are mostly nearly-equal, and because being wrong in this particular direction is
# dissipative rather than unstable. It is the same bargain HLL makes in `16` §3.
#
# ## 4. Minimal example: Sod, with no artificial viscosity anywhere

# %%
NX = 200
state_cc, T_END = cch_init("sod", NX, GAMMA)
cc, n_cc, n_neg = cch_solve(state_cc, GAMMA, T_END)
stag, n_stag = lagrangian_solve(lagrangian_init("sod", NX, GAMMA)[0], GAMMA, T_END)

xc = cc.centres
rho_e, u_e, e_e, p_e = exact_solution("sod", xc, T_END, GAMMA)
print(f"cell-centred: {n_cc} steps, no artificial viscosity, "
      f"{n_neg} steps with negative internal energy")
print(f"staggered   : {n_stag} steps, Kuropatenko viscosity active")
print(f"\n{'':14s} {'min rho':>10s} {'min eps':>10s} {'TV(rho)':>9s}")
print(f"{'cell-centred':14s} {cc.rho.min():10.4f} {cc.ei.min():10.4f} "
      f"{np.sum(np.abs(np.diff(cc.rho))):9.4f}")
print(f"{'staggered':14s} {stag.rho.min():10.4f} {stag.ei.min():10.4f} "
      f"{np.sum(np.abs(np.diff(stag.rho))):9.4f}")
print(f"{'exact':14s} {rho_e.min():10.4f} {e_e.min():10.4f} "
      f"{np.sum(np.abs(np.diff(rho_e))):9.4f}")

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, (q_cc, q_st, ref, title) in zip(axes.ravel(), [
        (cc.rho, stag.rho, rho_e, "density"),
        (cc.u, stag.u[1:-1], u_e, "velocity"),
        (cc.pressure(GAMMA), stag.pressure(GAMMA), p_e, "pressure"),
        (cc.ei, stag.ei, e_e, "specific internal energy")]):
    ax.plot(xc, ref, "k-", lw=2.5, alpha=0.3, label="exact")
    ax.plot(xc, q_cc, "C0-", lw=1.2, label="cell-centred (no $q$)")
    xs = stag.centres if len(q_st) == len(stag.centres) else stag.x[1:-1]
    ax.plot(xs, q_st, "C3--", lw=1.2, label="staggered (with $q$)")
    ax.set(title=f"{title}, t = {T_END}")
axes[0, 0].legend(fontsize=8)
for ax in axes[1]:
    ax.set_xlabel("x")
fig.suptitle("Sod: two Lagrangian discretisations, 200 cells")
fig.tight_layout()
plt.show()

# %% [markdown]
# Both are monotone and both put the three waves in the right place. The cell-centred run
# used **no artificial viscosity**, no coefficient, and no tuning — the dissipation needed to
# capture the shock came entirely from the nodal Riemann solver. In notebook `18` §7b the
# same problem with $q = 0$ crashed at this Courant number, and survived only at a
# twelve-times smaller step with a total variation of 91 against the exact 0.875.
#
# That is the single strongest practical argument for the cell-centred family.
#
# ## 5. Conservation
#
# A closed box, so nothing leaves through the boundary.

# %%
box0, _ = cch_init("sod", 200, GAMMA)
box0.u[:] = 0.0
E0, M0, S0 = box0.total_energy(), box0.momentum(), box0.entropy(GAMMA)
box, n_box, neg_box = cch_solve(box0, GAMMA, 0.15, left_bc="wall", right_bc="wall")

sbox0, _ = lagrangian_init("sod", 200, GAMMA)
sbox0.u[:] = 0.0
sE0, sS0 = sbox0.total_energy(), sbox0.entropy(GAMMA)
sbox, _ = lagrangian_solve(sbox0, GAMMA, 0.15, left_bc="wall", right_bc="wall")

print(f"closed box, t = 0.15, {n_box} cell-centred steps")
print(f"\n{'quantity':22s} {'cell-centred':>18s} {'staggered (18)':>18s}")
print(f"{'total energy drift':22s} {box.total_energy() / E0 - 1:+18.3e} "
      f"{sbox.total_energy() / sE0 - 1:+18.3e}")
print(f"{'mass drift':22s} {box.mc.sum() / box0.mc.sum() - 1:+18.3e} "
      f"{sbox.mc.sum() / sbox0.mc.sum() - 1:+18.3e}")
print(f"{'entropy produced':22s} {box.entropy(GAMMA) - S0:18.6f} "
      f"{sbox.entropy(GAMMA) - sS0:18.6f}")
print(f"{'kinetic energy':22s} {box.kinetic_energy():18.6f} "
      f"{sbox.kinetic_energy():18.6f}")
print(f"{'internal energy':22s} {box.internal_energy():18.6f} "
      f"{sbox.internal_energy():18.6f}")
print(f"\nmomentum {M0:+.4e} -> {box.momentum():+.4e}  "
      f"(not conserved, correctly: the walls exert force)")

# %% [markdown]
# **Total energy drift is exactly $0$** — not small, zero, to all 16 digits — and it comes
# from a telescoping sum rather than from the compatibility argument of `18` §2. The
# staggered scheme manages $2.2\times10^{-16}$, one ulp, because its half-sum node masses
# introduce a rounding that the flux form does not have. Both are exact for practical
# purposes; the point is that they get there by different routes, and the CCH route is
# easier to preserve when the scheme is generalised, because flux form survives changes that
# a hand-balanced identity does not.
#
# Mass is exact in both, for the same reason as `18`: cell masses are never updated.
#
# The interesting row is **entropy**. Both conserve energy exactly, so any difference in how
# much entropy they produce is a direct measure of numerical dissipation — and the
# cell-centred scheme produces **2.75 times more** (0.005283 against 0.001922). §7a is about
# where that extra dissipation goes.
#
# Momentum is not conserved, and should not be: rigid walls exert force on the fluid. A
# periodic domain would conserve it, and that is a useful check to write.
#
# ## 6. Convergence

# %%
sizes = (50, 100, 200, 400, 800)
errs = {"cell-centred": [], "staggered": []}
for nx in sizes:
    out_cc, _, _ = cch_solve(cch_init("sod", nx, GAMMA)[0], GAMMA, T_END)
    out_st, _ = lagrangian_solve(lagrangian_init("sod", nx, GAMMA)[0], GAMMA, T_END)
    for key, out in (("cell-centred", out_cc), ("staggered", out_st)):
        c = out.centres
        ref = exact_solution("sod", c, T_END, GAMMA)[0]
        m = (c > 0.05) & (c < 0.95)
        errs[key].append(float(np.sum(np.abs(out.rho[m] - ref[m]) * out.volumes[m])))

print(f"{'cells':>7s} {'cell-centred':>14s} {'order':>7s} {'staggered':>12s} {'order':>7s} "
      f"{'CCH/stag':>9s}")
for k, nx in enumerate(sizes):
    o_cc = "" if k == 0 else f"{np.log2(errs['cell-centred'][k - 1] / errs['cell-centred'][k]):7.3f}"
    o_st = "" if k == 0 else f"{np.log2(errs['staggered'][k - 1] / errs['staggered'][k]):7.3f}"
    print(f"{nx:7d} {errs['cell-centred'][k]:14.4e} {o_cc:>7s} {errs['staggered'][k]:12.4e} "
          f"{o_st:>7s} {errs['cell-centred'][k] / errs['staggered'][k]:8.1f}x")

fig, ax = plt.subplots(figsize=(6.5, 4.3))
for key, style in (("cell-centred", "o-"), ("staggered", "s-")):
    ax.loglog(sizes, errs[key], style, label=key)
ref_line = np.array(sizes, dtype=float)
ax.loglog(sizes, errs["staggered"][0] * (ref_line / ref_line[0]) ** -1.0, "k--", lw=1,
          label="order 1")
ax.loglog(sizes, errs["cell-centred"][0] * (ref_line / ref_line[0]) ** -0.5, "k:", lw=1,
          label="order 1/2")
ax.set(xlabel="cells", ylabel=r"$L_1$ error in density",
       title="Sod: the same frame, two discretisations")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# The cell-centred scheme measures **0.52 → 0.70**, climbing but well short of the staggered
# scheme's **0.93 → 1.07**. Because the orders differ, the gap *widens* with refinement: the
# error ratio goes from 2.2× at 50 cells to **6.1× at 800**. Refining the mesh does not help
# CCH catch up — it makes things relatively worse.
#
# That is worth sitting with, because it inverts the usual expectation. CCH is the more modern
# family, it is built on a Riemann solver rather than a hand-tuned viscosity, and in 1D on
# this problem it is simply less accurate. §7a says why, and the answer is not what the
# convergence plot suggests.
#
# ## 7. Failure modes
#
# ### 7a. Dissipation you cannot switch off
#
# Split the $L_1$ error by wave region. The wave positions come from the exact solution, so
# this is a decomposition of the error, not a fit.

# %%
ps, us = star_pressure((1.0, 0.75, 1.0), (0.125, 0.0, 0.1), GAMMA)
a_L = np.sqrt(GAMMA)
a_star = a_L * (ps / 1.0) ** ((GAMMA - 1) / (2 * GAMMA))
head = 0.3 + (0.75 - a_L) * T_END
tail = 0.3 + (us - a_star) * T_END
contact = 0.3 + us * T_END
mach = np.sqrt(((GAMMA + 1) * ps / 0.1 + (GAMMA - 1)) / (2 * GAMMA))
shock = 0.3 + mach * np.sqrt(GAMMA * 0.1 / 0.125) * T_END
print(f"wave positions at t = {T_END}: rarefaction {head:.3f}–{tail:.3f}, "
      f"contact {contact:.3f}, shock {shock:.3f}")

regions = [("undisturbed left", 0.05, head - 0.02),
           ("rarefaction HEAD", head - 0.02, head + 0.02),
           ("rarefaction fan", head + 0.02, tail - 0.01),
           ("fan tail", tail - 0.01, tail + 0.02),
           ("plateau", tail + 0.02, contact - 0.03),
           ("contact", contact - 0.03, contact + 0.03),
           ("post-shock plateau", contact + 0.03, shock - 0.03),
           ("shock", shock - 0.03, shock + 0.03)]

out_cc, _, _ = cch_solve(cch_init("sod", 400, GAMMA)[0], GAMMA, T_END)
out_st, _ = lagrangian_solve(lagrangian_init("sod", 400, GAMMA)[0], GAMMA, T_END)
print(f"\n{'region':22s} {'staggered':>12s} {'cell-centred':>14s} {'CCH/stag':>10s}")
totals = [0.0, 0.0]
for name, lo, hi in regions:
    row = []
    for out in (out_st, out_cc):
        c = out.centres
        ref = exact_solution("sod", c, T_END, GAMMA)[0]
        w = (c > lo) & (c < hi)
        row.append(float(np.sum(np.abs(out.rho[w] - ref[w]) * out.volumes[w])))
    totals[0] += row[0]
    totals[1] += row[1]
    print(f"{name:22s} {row[0]:12.3e} {row[1]:14.3e} "
          f"{row[1] / max(row[0], 1e-300):9.1f}x")
print(f"{'TOTAL':22s} {totals[0]:12.3e} {totals[1]:14.3e} "
      f"{totals[1] / totals[0]:9.1f}x")

# %% [markdown]
# The ordering is **monotone in smoothness**, and it is the whole story of this notebook:
#
# | region | smoothness | CCH / staggered |
# |---|---|---|
# | undisturbed left | constant | $\sim10^{4}$ (but $3\times10^{-4}$ absolute) |
# | rarefaction head | $C^0$, derivative jumps | 19× |
# | rarefaction fan | smooth | 7.1× |
# | fan tail | $C^0$ | 6.0× |
# | contact | discontinuous | 3.1× |
# | plateau | constant | 2.3× |
# | **shock** | **discontinuous** | **0.9× — CCH wins** |
#
# At the shock, where dissipation is physically required, the nodal Riemann solver is the
# right tool and slightly beats a tuned artificial viscosity. **Everywhere else it dissipates
# anyway**, because the $p_L - p_R$ term in $u^*$ does not know whether the pressure
# difference it sees is a shock or a smooth gradient.
#
# Kuropatenko's $q$, by contrast, is **exactly zero unless $\Delta u < 0$** (`18` §2) — it is
# a targeted term that switches itself off in expansion and in uniform flow. That selectivity
# is what buys the staggered scheme its factor of four, and it is the compensation for having
# to tune a viscosity at all.
#
# The $10^4$ ratio in the undisturbed region is the most eye-catching number and the least
# important: the absolute error there is $3\times10^{-4}$ against the staggered scheme's
# $3\times10^{-8}$, and it is localised just ahead of the rarefaction head rather than spread
# through the region. Ratios of tiny numbers deserve the absolute column beside them.
#
# **The cure, which this notebook does not implement:** production CCH schemes reconstruct a
# limited linear profile in each cell before the nodal solve, exactly as `13` §3 does for
# fluxes. That makes the scheme second order on smooth data and removes most of this table.
# It is the single biggest omission here and is exercise 2.
#
# ### 7b. The recovery step — a danger that did not materialise
#
# $\varepsilon = E - u^2/2$ is a subtraction of two positive numbers. When the flow is fast
# and cold, $u^2/2 \approx E$ and the subtraction cancels catastrophically — the textbook
# objection to total-energy formulations. Let us try to trigger it.

# %%
print("strong expansion into near-vacuum; how close does eps get to zero?")
print(f"{'rho_R':>9s} {'p_R':>9s} {'u_L':>6s} {'u_R':>6s} {'steps':>7s} "
      f"{'neg-eps steps':>14s} {'min eps':>12s} {'min rho':>12s}")
for rho_r, p_r, u_l, u_r in ((0.125, 0.1, 0.0, 0.0), (1e-3, 1e-4, -2.0, 2.0),
                             (1e-4, 1e-6, -5.0, 5.0), (1e-6, 1e-8, -10.0, 10.0),
                             (1e-6, 1e-10, -20.0, 20.0)):
    nx = 200
    xs = np.linspace(0.0, 1.0, nx + 1)
    cen = 0.5 * (xs[:-1] + xs[1:])
    rho0 = np.where(cen > 0.5, rho_r, 1.0)
    p0 = np.where(cen > 0.5, p_r, 1.0)
    st = CellCentredState(x=xs, rho=rho0,
                          u=np.where(cen > 0.5, u_r, u_l).astype(float),
                          ei=p0 / ((GAMMA - 1.0) * rho0), mc=rho0 * np.diff(xs))
    with np.errstate(all="ignore"):
        out, n_s, n_bad = cch_solve(st, GAMMA, 0.1, courant=0.2)
    print(f"{rho_r:9.0e} {p_r:9.0e} {u_l:6.1f} {u_r:6.1f} {n_s:7d} {n_bad:14d} "
          f"{out.ei.min():12.3e} {out.rho.min():12.3e}")

# %% [markdown]
# **It never happens.** Even with the right state at $\rho = 10^{-6}$, $p = 10^{-10}$ and the
# two halves flying apart at $u = \pm 20$, the internal energy stays positive — down to
# $2.5\times10^{-4}$, but positive, and not one step out of 2,218 produced a negative value.
#
# I expected this demo to fail and it did not, so the honest conclusion is the one the
# measurement supports: **in 1D, with the acoustic nodal solver and a cell-centred layout,
# the recovery step is robust.** The reason is that $u^*$ is an impedance-weighted average, so
# a near-vacuum cell has tiny $z$ and contributes almost nothing to the node velocity — the
# scheme refuses to accelerate the vacuum, which is exactly the right instinct.
#
# The concern is real in the literature, and worth knowing about for the exam, but it belongs
# to 2D and to less dissipative nodal solvers than this one. If you assert it, assert it as
# *a known risk of total-energy formulations*, not as something this code demonstrates.
#
# ### 7c. The free boundary does work, and energy leaves without warning

# %%
print("energy accounting with FREE boundaries (u* = u_cell, p* = p_cell at the ends)")
print(f"{'test':15s} {'steps':>7s} {'energy drift':>14s} {'boundary p* u* != 0?':>22s}")
for test in ("sod", "rarefactions", "noh"):
    st0, t_end = cch_init(test, 200, GAMMA)
    e_init = st0.total_energy()
    with np.errstate(all="ignore"):
        out, n_s, _ = cch_solve(st0, GAMMA, t_end, courant=0.2)
    p_end = out.pressure(GAMMA)
    work = abs(p_end[0] * out.u[0]) + abs(p_end[-1] * out.u[-1])
    print(f"{test:15s} {n_s:7d} {out.total_energy() / e_init - 1:+14.3e} "
          f"{work:22.4e}")

# %% [markdown]
# All three drift, and by a lot: Sod **+15%**, the two-rarefaction test **−8%**, Noh
# **+64%**. Nothing in any of the runs warns you.
#
# That is not a bug. With a free boundary $u^* = u_{\text{cell}}$ and
# $p^* = p_{\text{cell}}$, so the boundary term $p^*u^*$ in §2 is nonzero and energy
# legitimately flows in or out of the domain. The §5 conservation check only means anything
# in a **closed** system — which is why §5 used walls.
#
# Note that the last column does *not* explain the drift: it is the instantaneous boundary
# work at the final step, and for Noh it is $8\times10^{-7}$ against a 64% drift. The drift
# is the **time integral** of that term over the whole run, accumulated while the waves were
# still at the boundary. Measuring it needs the integral, which is exercise 3 — and that is
# the one diagnostic that distinguishes an honest outflow from a scheme defect like the one
# `18` §7a produced.
#
# ### 7d. Everything in `18` §7c and §7d still applies
#
# CCH is a Lagrangian method, so it inherits the two problems that are properties of the
# frame rather than of the discretisation: the Noh wall-heating error, and the fact that the
# mesh eventually deforms past usefulness. Notebook `19` is the answer to the second for both
# families — rezone and remap do not care which scheme produced the deformed mesh.

# %% [markdown]
# ## 8. Comparison
#
# | | staggered (`18`) | **cell-centred (here)** |
# |---|---|---|
# | Velocity lives | on the nodes | **in the cells** |
# | Nodal mass / dual mesh | **required** | none |
# | Mesh velocity from | the momentum equation | **a nodal Riemann solver** |
# | Evolved energy | internal, $\varepsilon$ | **total, $E = \varepsilon + u^2/2$** |
# | Internal energy obtained by | evolution | **subtraction**, $E - u^2/2$ |
# | Total energy conserved by | the compatibility argument (`18` §2) | **flux telescoping** |
# | Measured energy drift | 2.2e-16 | **exactly 0** |
# | Artificial viscosity | **required** — $q=0$ crashes | **none needed** |
# | Viscous timestep limit | yes (`18` §7b) | **no** |
# | Entropy produced (closed box) | **0.00192** | 0.00528 — **2.75× more** |
# | Order on Sod | **~1.0** | ~0.6–0.7 |
# | $L_1$ at 200 cells | **2.70e-03** | 1.01e-02 (3.8×) |
# | Best at the shock | 1.0× | **0.9×** |
# | Worst in the rarefaction fan | 1.0× | 7.1× |
# | Extends to unstructured 2D | awkward (dual mesh) | **natural** |
# | 2D nodal solver | n/a | **the hard part** (GLACE, EUCCLHYD) |
#
# **What to say about Q10.** The two families answer the same question — how do you advance
# the Euler equations on a mesh that moves with the fluid — and differ in where the velocity
# lives. Everything else follows from that one choice: the staggered scheme needs a dual mesh
# and an artificial viscosity and gets exact energy conservation from a carefully balanced
# identity; the cell-centred scheme needs a nodal Riemann solver and gets energy conservation
# for free from flux form, at the price of dissipation it cannot direct.
#
# In 1D the staggered scheme wins on accuracy by a factor of four, which is why
# `refs/PF2/lagr_stag.m` is the reference code and why notebook `18` leads. In 2D on
# unstructured meshes the dual-mesh problem is severe enough that the cell-centred family has
# largely taken over in new codes — and that reversal, not the 1D numbers, is the reason the
# question asks for both.

# %% [markdown]
# ## 9. Exercises
#
# 1. Replace the acoustic nodal solver with the **exact** Riemann solver from `16` §3 (it is
#    already implemented as `star_pressure`). §3 measured the acoustic one 14% and 20% out on
#    a Sod jump — does fixing that improve the §6 order, or does it only change the
#    dissipation's distribution in §7a?
# 2. The big omission: add a **limited linear reconstruction** in each cell before the nodal
#    solve, using `LIMITERS` from `cfphys.pde`. Predict first which rows of the §7a table
#    should improve and which should not, then measure. Does the order reach 2 on a smooth
#    problem?
# 3. Implement explicit **boundary work accounting**: integrate $p^*u^*$ at the two ends over
#    the run and add it to the energy budget. Re-run §7c and confirm the 8% drift is fully
#    explained. This is the diagnostic that distinguishes a leak from an outflow.
# 4. Make a periodic version and check that **momentum** is conserved to round-off, which §5
#    could not test with walls. Then break it by averaging the two adjacent cell velocities
#    instead of solving the Riemann problem — §2 claims that is non-conservative, so measure
#    by how much.
#
# ## 10. References
#
# - Kuchařík, *Fluid Simulations of Laser-Produced Plasmas* (`refs/PF2/main.pdf`) — the
#   staggered scheme of `18`; this notebook is the cell-centred counterpart the state-exam
#   question also asks for.
# - Després, Mazeran, *Lagrangian gas dynamics in two dimensions and Lagrangian systems*,
#   Arch. Ration. Mech. Anal. 178 (2005) 327 — the GLACE nodal solver.
# - Maire, Abgrall, Breil, Ovadia, *A cell-centered Lagrangian scheme for two-dimensional
#   compressible flow problems*, SIAM J. Sci. Comput. 29 (2007) 1781 — EUCCLHYD, and the
#   clearest statement of the total-energy formulation of §2.
# - Maire, *A high-order cell-centered Lagrangian scheme for compressible fluid flows in
#   two-dimensional cylindrical geometry*, J. Comput. Phys. 228 (2009) 6882 — the limited
#   reconstruction of exercise 2.
# - Dukowicz, *A general, non-iterative Riemann solver for Godunov's method*,
#   J. Comput. Phys. 61 (1985) 119 — the acoustic solver of §2.
# - Caramana, Burton, Shashkov, Whalen, J. Comput. Phys. 146 (1998) 227 — the compatibility
#   argument the §5 comparison is against.
# - Loubère, Maire, Váchal, *A second-order compatible staggered Lagrangian hydrodynamics
#   scheme using a cell-centred multidimensional approximate Riemann solver*,
#   Procedia Comput. Sci. 1 (2010) 1931 — a hybrid of the two families, and Váchal is at
#   FJFI.
# - Implementation: `shared/cfphys/hydro/cch.py`.
