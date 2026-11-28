# %% [markdown]
# # 18 — Lagrangian hydrodynamics
#
# **What this method is for.** Notebook `16` solved the Euler equations on a fixed mesh and
# measured a convergence order of **0.61** on Sod's problem — far below the scheme's nominal
# first order. The culprit was advection across the contact discontinuity: material flows
# through cell faces, the flux is an average, and the interface smears a little more every
# step.
#
# The Lagrangian frame removes that error by removing advection. Let the mesh move *with*
# the fluid. Then no mass ever crosses a face, each cell keeps the material it started
# with, and a material interface sits on a mesh node and stays perfectly sharp forever.
# The same problem, the same mesh resolution, and the error falls by a factor of seven.
#
# What you pay is that the mesh is now part of the solution, and it can deform until it is
# useless. That is the subject of `19`.
#
# This notebook also introduces the single most important structural idea in Lagrangian
# hydrocodes: a **compatible** discretisation, in which the kinetic energy the nodes lose is
# *exactly* the internal energy the cells gain. §5 measures that to one unit in the last
# place.
#
# **Read before:** `16_euler_equations` (the system, the Riemann problem, the exact
# solution used as the yardstick here), `17_unstructured_meshes` §2 (what a moving mesh
# costs), `02_mechanics_statphys` §3 (why symplectic-style staggering in time matters).
# **Next:** `19_ale_remap` fixes the mesh when it deforms too far; `27_cell_centred_hydro`
# is the other discretisation of this same frame, and compares against this notebook
# measurement by measurement.

# %%
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

from cfphys.hydro import (LagrangianState, exact_solution, kuropatenko, lagrangian_init,
                          lagrangian_solve, lagrangian_step, lagrangian_timestep)
from cfphys.util import use_style

use_style()
GAMMA = 1.4

# %% [markdown]
# ## 2. Theory
#
# ### The same equations, in the frame of the fluid
#
# Replace the partial time derivative by the **material derivative**
# $\mathrm{d}/\mathrm{d}t = \partial_t + u\,\partial_x$, which follows a fluid element, and
# the Euler system becomes
#
# $$\frac{\mathrm{d}\rho}{\mathrm{d}t} = -\rho\,\frac{\partial u}{\partial x},\qquad
# \rho\frac{\mathrm{d}u}{\mathrm{d}t} = -\frac{\partial p}{\partial x},\qquad
# \rho\frac{\mathrm{d}\varepsilon}{\mathrm{d}t} = -p\,\frac{\partial u}{\partial x}$$
#
# Every advective term is gone. The first equation is not even solved: if a cell holds a
# fixed mass $m_c$ and its volume is $V_c$, then
#
# $$\rho_c = \frac{m_c}{V_c}$$
#
# exactly, at all times, to round-off. **Mass conservation stops being a property of the
# scheme and becomes an identity.**
#
# ### Staggered discretisation
#
# The remaining two equations want different homes. Velocity moves the mesh, so it belongs
# on the **nodes**; pressure and internal energy are properties of a volume of material, so
# they belong in the **cells**:
#
# ```
#   nodes:   x_0      x_1      x_2            u, m_n      (n+1 of them)
#            |--------|--------|--------
#   cells:       c_0      c_1                 rho, eps, p, m_c, V_c   (n of them)
# ```
#
# A node's mass is half of each cell it touches, $m_{n,i} = (m_{c,i-1} + m_{c,i})/2$, with
# halves at the ends. The three updates are then:
#
# $$u_i^{n+1} = u_i^n - \frac{\Delta t}{m_{n,i}}\left(P_i - P_{i-1}\right)$$
#
# $$x_i^{n+1} = x_i^n + \Delta t\; u_i^{n+1/2},
# \qquad u^{n+1/2} = \tfrac{1}{2}\left(u^n + u^{n+1}\right)$$
#
# $$\varepsilon_c^{n+1} = \varepsilon_c^n
# - \frac{\Delta t}{m_c}\,P_c\left(u_{c+1}^{n+1/2} - u_c^{n+1/2}\right)$$
#
# with $P = p + q$, the pressure plus the artificial viscosity below. The mesh moves at the
# **time-centred** velocity, which is the same trick as the velocity Verlet scheme of
# notebook `06`, for the same reason.
#
# ### Compatibility: why those exact choices
#
# Sum the kinetic energy change over all nodes:
#
# $$\Delta \text{KE} = \sum_i m_{n,i}\,\frac{(u^{n+1})^2 - (u^n)^2}{2}
# = \sum_i m_{n,i}\,(u^{n+1} - u^n)\,u^{n+1/2}
# = -\Delta t \sum_i \left(P_i - P_{i-1}\right)u_i^{n+1/2}$$
#
# Summing by parts over the cells instead,
#
# $$\Delta \text{KE} = \Delta t \sum_c P_c\left(u_{c+1}^{n+1/2} - u_c^{n+1/2}\right)
# = -\Delta \text{IE}$$
#
# which is precisely the internal energy equation above, with a minus sign. **Total energy
# is conserved identically**, for any timestep, to round-off — not approximately, and not
# only in the limit $\Delta t \to 0$.
#
# This only works because three choices line up: the same $P$ in both equations, the same
# $u^{n+1/2}$ in both, and the node masses being exactly half-sums of the cell masses.
# Change any one and the telescoping fails. §7a changes one and measures what happens.
#
# ### Artificial viscosity
#
# With no advection there is also no numerical diffusion, and therefore nothing to give a
# shock a finite width. A Lagrangian scheme run inviscid does not smear a shock — it
# oscillates violently and then produces negative density. Something dissipative has to be
# added by hand.
#
# **Kuropatenko's** bulk viscosity, active only in compression:
#
# $$q_c = \begin{cases}
# 0 & \Delta u \ge 0\\[2pt]
# \rho_c\left(g_4\,\Delta u - \sqrt{g_4^2\,\Delta u^2 + c_s^2}\right)\Delta u & \Delta u < 0
# \end{cases}
# \qquad g_4 = \frac{\gamma + 1}{4},\quad \Delta u = u_{c+1} - u_c$$
#
# The square root interpolates between the two limits that matter: for a weak shock
# $|\Delta u| \ll c_s$ it reduces to the linear, acoustic $-\rho c_s \Delta u$; for a strong
# shock it becomes the quadratic $-2g_4\rho\,\Delta u^2$. One formula, no tuning
# coefficient — which is unusual and is why it is the one Kuchařík's codes use.
#
# ### Timestep
#
# The acoustic CFL condition on the cell size, plus a cap on how fast $\Delta t$ may grow:
#
# $$\Delta t = \min\left(\min_c \frac{C\,V_c}{c_{s,c}},\; 1.2\,\Delta t_{\text{prev}}\right)$$
#
# The growth cap looks like an arbitrary guard and is not: a cell that is about to be
# shocked gives no warning in its *current* sound speed, so the step has to be prevented
# from running ahead of the physics. §7c shows what that guard does not cover.

# %% [markdown]
# ## 3. The core algorithm
#
# The whole scheme, as `cfphys.hydro.lagrangian_step` implements it:
#
# ```python
# p = (gamma - 1) * rho * ei
# q = kuropatenko(rho, np.diff(u), ei, gamma)
# P = p + q
#
# u_new[1:-1] = u[1:-1] - dt / mn[1:-1] * (P[1:] - P[:-1])   # momentum
# u_half      = 0.5 * (u + u_new)                             # time centring
# x_new       = x + dt * u_half                               # the mesh moves
# rho_new     = mc / np.diff(x_new)                           # geometry, not a PDE
# ei_new      = ei - dt * P * np.diff(u_half) / mc            # same P, same u_half
# ```
#
# Six lines. Note what is absent: no fluxes, no Riemann solver, no reconstruction, no
# limiter. The mesh does the work that all of those machinery did in `16`.

# %% [markdown]
# ## 4. Minimal example: Sod in the Lagrangian frame

# %%
NX = 200
state, T_END = lagrangian_init("sod", NX, GAMMA)
final, n_steps = lagrangian_solve(state, GAMMA, T_END)
xc = final.centres
rho_e, u_e, e_e, p_e = exact_solution("sod", xc, T_END, GAMMA)

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, (num, ref, title) in zip(axes.ravel(), [
        (final.rho, rho_e, "density"),
        (final.u[1:-1], exact_solution("sod", final.x[1:-1], T_END, GAMMA)[1], "velocity"),
        (final.pressure(GAMMA), p_e, "pressure"),
        (final.volumes / (1.0 / NX), np.ones_like(xc), "cell volume / initial")]):
    xs = final.x[1:-1] if title == "velocity" else xc
    ax.plot(xs, ref, "k-", lw=2.5, alpha=0.35, label="exact" if title != "cell volume / initial"
            else "undeformed")
    ax.plot(xs, num, "o-", ms=2, lw=1)
    ax.set(title=f"{title},  t = {T_END},  {n_steps} steps")
    ax.legend(fontsize=8)
for ax in axes[1]:
    ax.set_xlabel("x")
fig.suptitle("Sod shock tube, staggered Lagrangian, 200 cells")
fig.tight_layout()
plt.show()

print(f"mass:   initial {state.mc.sum():.15f}   final {final.mc.sum():.15f}")
print(f"        cell masses are constant by construction: "
      f"max change {np.max(np.abs(final.mc - state.mc)):.1e}")
print(f"volume: min {final.volumes.min():.4e}  max {final.volumes.max():.4e}  "
      f"ratio {final.volumes.max() / final.volumes.min():.2f}")
print(f"nodes moved by up to {np.max(np.abs(final.x - state.x)):.4f} "
      f"({np.max(np.abs(final.x - state.x)) * NX:.1f} initial cell widths)")

# %% [markdown]
# The bottom-right panel is the one with no counterpart in notebook `16`: the mesh itself.
# Cells in the rarefaction have stretched, cells behind the shock have been squeezed to 37%
# of their original width — a 4.8:1 spread across the mesh — and the nodes have moved by up
# to 54 cell widths. The contact discontinuity is not smeared at all: it is a node.
#
# ## 5. Conservation and compatibility, measured
#
# Energy conservation needs a closed system, so this runs the same pressure jump between
# two rigid walls. The exact answer is unknown; the exact *total energy* is not.

# %%
closed, _ = lagrangian_init("sod", 200, GAMMA)
closed.u[:] = 0.0
E0, S0 = closed.total_energy(), closed.entropy(GAMMA)
box, n_box = lagrangian_solve(closed, GAMMA, 0.15, left_bc="wall", right_bc="wall")

print(f"closed box, {n_box} steps")
print(f"  total energy   {E0:.15f}  ->  {box.total_energy():.15f}")
print(f"  relative drift {box.total_energy() / E0 - 1.0:+.3e}   ({np.finfo(float).eps:.2e} = 1 ulp)")
print(f"  kinetic {box.kinetic_energy():.6f}  internal {box.internal_energy():.6f}")
print(f"  entropy        {S0:.6f}  ->  {box.entropy(GAMMA):.6f}   "
      f"(must not decrease)")
print(f"  mass           {closed.mc.sum():.15f}  ->  {box.mc.sum():.15f}")

# %% [markdown]
# **Total energy drifts by 2.2e-16 — one unit in the last place, over 350 timesteps.** That
# is not a well-tuned scheme; it is an algebraic identity, and it holds for any timestep
# that does not crash. Mass is identical to all 15 digits because the cell masses are never
# updated at all.
#
# Entropy rises slightly, which is required: the artificial viscosity is irreversible and
# the shock has to generate entropy. A scheme whose entropy *fell* would be extracting work
# from heat.
#
# ## 6. Convergence: this is where the moving mesh pays off
#
# The same measurement as `16` §6 — $L_1$ error in density against the exact Riemann
# solution — on the same problem, so the two are directly comparable.

# %%
sizes = (50, 100, 200, 400, 800)
errs = []
for nx in sizes:
    st, T = lagrangian_init("sod", nx, GAMMA)
    out, _ = lagrangian_solve(st, GAMMA, T)
    c = out.centres
    ref = exact_solution("sod", c, T, GAMMA)[0]
    m = (c > 0.05) & (c < 0.95)
    errs.append(float(np.sum(np.abs(out.rho[m] - ref[m]) * out.volumes[m])))

eulerian = {101: 1.730e-2, 201: 1.113e-2, 401: 7.206e-3, 801: 4.726e-3, 1601: 3.092e-3}
print(f"{'cells':>7s} {'L1 (Lagrangian)':>17s} {'order':>7s}    {'L1 (Eulerian HLLC, 16 S6)':>27s}")
for k, (nx, e) in enumerate(zip(sizes, errs)):
    order = "" if k == 0 else f"{np.log2(errs[k - 1] / e):7.3f}"
    eul = eulerian.get(nx + 1, None)
    print(f"{nx:7d} {e:17.4e} {order:>7s}    "
          f"{'' if eul is None else f'{eul:.4e}  ({eul / e:.1f}x larger)':>27s}")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.loglog(sizes, errs, "o-", label="Lagrangian (this notebook)")
ax.loglog(list(eulerian), list(eulerian.values()), "s-", label="Eulerian HLLC (16)")
ref = np.array(sizes, dtype=float)
ax.loglog(sizes, errs[0] * (ref / ref[0]) ** -1.0, "k--", lw=1, label="order 1")
ax.loglog(sizes, errs[0] * (ref / ref[0]) ** -0.5, "k:", lw=1, label="order 1/2")
ax.set(xlabel="cells", ylabel=r"$L_1$ error in density", title="Sod: same problem, two frames")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# The measured order climbs from 0.93 to 1.07 — essentially **first order**, the scheme's
# nominal rate. Compare notebook `16`, where every Eulerian scheme was stuck near 0.6 on
# this same problem.
#
# The error itself is **seven times smaller** at matched resolution. Both facts come from
# the same cause: in notebook `16` the contact discontinuity smeared over more cells every
# step and its $\mathcal{O}(\Delta x^{1/2})$ error dominated; here the contact is a node
# and contributes nothing. What is left is the shock, which artificial viscosity smears over
# a fixed small number of cells — a first-order error, and a much smaller one.
#
# This is the central practical argument for Lagrangian hydrodynamics, and it is why
# laser-plasma codes are built this way: the features you care about are material
# interfaces, and this frame does not smear them.

# %% [markdown]
# ## 7. Failure modes
#
# ### 7a. Break compatibility and energy conservation is simply gone
#
# One change to §3: use the new velocity $u^{n+1}$ in the energy equation instead of the
# time-centred $u^{n+1/2}$. It is just as consistent, just as stable, and looks entirely
# reasonable.

# %%
def step_variant(st, dt, time_centred):
    """The scheme of S3, with one switch: which velocity the energy equation sees."""
    P = st.pressure(GAMMA) + kuropatenko(st.rho, np.diff(st.u), st.ei, GAMMA)
    u_new = np.empty_like(st.u)
    u_new[1:-1] = st.u[1:-1] - dt / st.mn[1:-1] * (P[1:] - P[:-1])
    u_new[0] = u_new[-1] = 0.0                                  # rigid walls
    u_half = 0.5 * (st.u + u_new)
    x_new = st.x + dt * u_half
    u_work = u_half if time_centred else u_new                  # <- the only difference
    return replace(st, x=x_new, u=u_new, rho=st.mc / np.diff(x_new),
                   ei=st.ei - dt * P * np.diff(u_work) / st.mc)


print(f"{'energy eq. uses':>20s} {'steps':>6s} {'initial E':>14s} {'final E':>14s} {'drift':>12s}")
for centred in (True, False):
    st, _ = lagrangian_init("sod", 200, GAMMA)
    st.u[:] = 0.0
    E_init, dt, t, k = st.total_energy(), 1e-6, 0.0, 0
    while t < 0.15:
        dt = min(lagrangian_timestep(st, GAMMA, 0.25, dt), 0.15 - t)
        st = step_variant(st, dt, centred)
        t += dt
        k += 1
    label = "u^{n+1/2}" if centred else "u^{n+1}"
    print(f"{label:>20s} {k:6d} {E_init:14.10f} {st.total_energy():14.10f} "
          f"{st.total_energy() / E_init - 1.0:+12.3e}")

# %% [markdown]
# Energy conservation goes from $2.2\times 10^{-16}$ to $-1.0\times10^{-3}$: **thirteen
# orders of magnitude**, from an identity to a 0.1% leak per 0.15 time units. In a long run
# that is a slow, silent cooling of the entire simulation.
#
# No convergence study would catch this. Both variants converge, at the same order, to the
# same solution. The difference only shows in a conserved quantity, which is why hydrocodes
# monitor total energy every step and why "compatible" is a design requirement rather than
# a nicety.
#
# ### 7b. Artificial viscosity: there is a window, and both edges are cliffs

# %%
def step_scaled_q(st, dt, scale):
    P = st.pressure(GAMMA) + scale * kuropatenko(st.rho, np.diff(st.u), st.ei, GAMMA)
    u_new = np.empty_like(st.u)
    u_new[1:-1] = st.u[1:-1] - dt / st.mn[1:-1] * (P[1:] - P[:-1])
    u_new[0], u_new[-1] = u_new[1], u_new[-2]
    u_half = 0.5 * (st.u + u_new)
    x_new = st.x + dt * u_half
    return replace(st, x=x_new, u=u_new, rho=st.mc / np.diff(x_new),
                   ei=st.ei - dt * P * np.diff(u_half) / st.mc)


print(f"{'q scale':>8s} {'courant':>8s} {'L1':>12s} {'TV(rho)':>10s} {'min rho':>11s}")
for scale, courant in ((0.0, 0.25), (0.0, 0.02), (0.25, 0.25), (0.5, 0.25),
                       (1.0, 0.25), (2.0, 0.25), (4.0, 0.25), (4.0, 0.10)):
    st, T = lagrangian_init("sod", 200, GAMMA)
    dt, t, dead = 1e-6, 0.0, False
    with np.errstate(all="ignore"):
        while t < T:
            dt = min(lagrangian_timestep(st, GAMMA, courant, dt), T - t)
            st = step_scaled_q(st, dt, scale)
            t += dt
            if np.any(st.volumes <= 0.0) or not np.all(np.isfinite(st.rho)):
                dead = True
                break
    if dead:
        print(f"{scale:8.2f} {courant:8.2f} {'crashed':>12s} {'':>10s} {'':>11s}")
        continue
    c = st.centres
    ref = exact_solution("sod", c, T, GAMMA)[0]
    m = (c > 0.05) & (c < 0.95)
    print(f"{scale:8.2f} {courant:8.2f} "
          f"{float(np.sum(np.abs(st.rho[m] - ref[m]) * st.volumes[m])):12.4e} "
          f"{np.sum(np.abs(np.diff(st.rho))):10.4f} {st.rho.min():+11.4f}")
print(f"{'exact':>8s} {'':>8s} {0.0:12.4e} {np.sum(np.abs(np.diff(ref))):10.4f} "
      f"{ref.min():+11.4f}")

# %% [markdown]
# Three distinct failures and one optimum:
#
# - **$q = 0$ at the normal timestep: crashed.** With no dissipation and no advection there
#   is nothing to resolve the shock with.
# - **$q = 0$ at a twelve-times smaller timestep: survives, and is useless.** Total
#   variation **91.2** against the exact solution's 0.88 — the whole post-shock region is
#   ringing — and an $L_1$ error 30 times the best value. Inviscid Lagrangian hydrodynamics
#   does not merely need a smaller step; it is wrong.
# - **$q \times 0.5$ is the optimum here**, at $2.1\times10^{-3}$, with the right total
#   variation.
# - **$q \times 4$ crashes at Courant 0.25 but runs fine at 0.10**, with a 2.8 times larger
#   error. So that crash is a *timestep* problem, not a viscosity problem: the artificial
#   viscosity adds a diffusive term whose own stability limit the acoustic CFL condition of
#   §2 never accounted for. Strong viscosity needs a smaller Courant number, and a code
#   that scales $q$ up without also limiting $\Delta t$ will fail for a reason that looks
#   nothing like its cause.
#
# Kuropatenko's unscaled formula sits within a factor of two of the optimum with no tuning,
# which is the practical reason to prefer it over the classic von Neumann-Richtmyer form.
#
# ### 7c. Strong compression: the Noh problem, and an error that will not converge
#
# Two cold streams at $u = \pm 1$ collide. The analytic planar solution is a uniform
# stagnant plateau at $\rho_2 = \rho_0 (\gamma+1)/(\gamma-1) = 6$ for $\gamma = 1.4$,
# bounded by two outgoing shocks.

# %%
print(f"{'cells':>7s} {'steps':>7s} {'plateau rho':>13s} {'error':>9s} {'peak rho':>10s} "
      f"{'min V / V_0':>13s}")
for nx in (100, 200, 400, 800):
    st, _ = lagrangian_init("noh", nx, GAMMA)
    out, k = lagrangian_solve(st, GAMMA, 0.3, courant=0.2)
    core = np.abs(out.centres - 0.5) < 0.05
    plateau = out.rho[core].mean()
    print(f"{nx:7d} {k:7d} {plateau:13.4f} {abs(plateau / 6.0 - 1) * 100:8.2f}% "
          f"{out.rho.max():10.4f} {out.volumes.min() * nx:13.4f}")
print(f"{'exact':>7s} {'':>7s} {6.0:13.4f} {0.0:8.2f}% {6.0:10.4f}")

fig, ax = plt.subplots(figsize=(7, 4))
for nx in (100, 400):
    st, _ = lagrangian_init("noh", nx, GAMMA)
    out, _ = lagrangian_solve(st, GAMMA, 0.3, courant=0.2)
    ax.plot(out.centres, out.rho, "o-", ms=2, lw=1, label=f"{nx} cells")
ax.axhline(6.0, color="k", ls="--", lw=1, label=r"exact plateau $\rho_2 = 6$")
ax.set(xlabel="x", ylabel=r"$\rho$", xlim=(0.2, 0.8),
       title="Noh problem at t = 0.3: the plateau converges, the spike does not")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# The plateau converges cleanly: 1.33% → 0.65% → 0.33% → 0.16%, halving at each refinement,
# first order as expected.
#
# The **peak** does not. It sits at 6.34 — 5.7% above the exact value — at every resolution
# from 100 to 800 cells. This is the classic **Noh wall-heating** error: at the stagnation
# point the artificial viscosity does work on a cell that should be in perfect symmetric
# compression, the cell is heated, and the heating does not go away with refinement because
# it is a property of the discretisation at the symmetry plane, not a truncation error.
#
# Note also `min V / V_0 = 0.1577` at **every** resolution — exactly $1/6.34$. It has to be:
# $\rho = m/V$, so the compression ratio and the density peak are the same number. The mesh
# records the error directly.
#
# This error is well known, has its own literature, and is not fully solved. It is the kind
# of thing a convergence study alone will never reveal — you have to know the exact answer.
#
# ### 7d. And eventually the mesh is the problem
#
# In §4 the cells behind the shock lost nearly two thirds of their width in 0.2 time units
# of a very gentle problem; the Noh test above compresses them by a factor 6.3. Nothing in the scheme prevents a cell reaching
# zero volume, at which point $\rho = m/V$ diverges and the run ends.
#
# In 1D that is survivable, and `lagrangian_solve` simply stops when it happens. In 2D the
# cells can also shear and tangle without ever reaching zero volume, which is much worse:
# the run continues, quietly, on an invalid mesh. That is what notebook `19` exists to fix.

# %% [markdown]
# ## 8. Cost and comparison
#
# A validation worth having: drive a piston into gas at rest and compare the post-shock
# state against the Rankine-Hugoniot relations, which follow from conservation alone and
# know nothing about any scheme.

# %%
a0 = np.sqrt(GAMMA)
print(f"{'u_piston':>9s} {'Mach':>8s} {'rho2 num':>10s} {'rho2 exact':>11s} {'err':>7s} "
      f"{'p2 num':>9s} {'p2 exact':>10s} {'front':>8s} {'exact':>8s}")
for u_p in (0.5, 1.0, 2.0):
    nx = 400
    xs = np.linspace(0.0, 1.0, nx + 1)
    mc = np.diff(xs)
    mn = np.zeros(nx + 1)
    mn[1:-1] = 0.5 * (mc[:-1] + mc[1:])
    mn[0], mn[-1] = 0.5 * mc[0], 0.5 * mc[-1]
    st = LagrangianState(x=xs, u=np.zeros(nx + 1), mn=mn, rho=np.ones(nx),
                         ei=np.ones(nx) / (GAMMA - 1.0), mc=mc)
    T, dt, t = 0.2, 1e-6, 0.0
    while t < T:
        dt = min(lagrangian_timestep(st, GAMMA, 0.2, dt), T - t)
        st = lagrangian_step(st, GAMMA, dt, left_bc="piston", right_bc="free", piston=u_p)
        t += dt
    # the piston speed fixes the shock Mach number through the RH relations
    mach = brentq(lambda M: 2.0 / (GAMMA + 1.0) * (M - 1.0 / M) * a0 - u_p, 1.0 + 1e-12, 50.0)
    rho2 = ((GAMMA + 1.0) * mach ** 2) / ((GAMMA - 1.0) * mach ** 2 + 2.0)
    p2 = (2.0 * GAMMA * mach ** 2 - (GAMMA - 1.0)) / (GAMMA + 1.0)
    hot = st.rho > 1.05
    print(f"{u_p:9.1f} {mach:8.4f} {st.rho[hot].mean():10.4f} {rho2:11.4f} "
          f"{abs(st.rho[hot].mean() / rho2 - 1) * 100:6.2f}% "
          f"{st.pressure(GAMMA)[hot].mean():9.4f} {p2:10.4f} "
          f"{st.centres[np.flatnonzero(hot)[-1]]:8.4f} {mach * a0 * T:8.4f}")

# %% [markdown]
# Post-shock density and pressure within 1.3% of the exact jump conditions, and the shock
# front within 2.5%, across a Mach range of 1.3 to 2.4. The remaining error is the viscous
# shock width, which is what sets the front-detection threshold.
#
# | | Eulerian (`16`) | **Lagrangian (here)** |
# |---|---|---|
# | Advection term | solved, with a Riemann solver | **absent** |
# | Mass conservation | exact, by flux telescoping | **an identity**, $\rho = m/V$ |
# | Total energy | approximate | **exact**, by compatibility |
# | Contact discontinuities | smear every step | **never smear** |
# | Order on Sod | ~0.6 | **~1.0** |
# | $L_1$ error, matched cells | 1x | **1/7** |
# | Shock capturing | the Riemann solver does it | **artificial viscosity**, needed |
# | Cost per step | Riemann solve per face | 6 array operations |
# | Survives large deformation | yes, trivially | **no** — this is the whole problem |
# | Resolution follows | the mesh you chose | **the material**, automatically |
#
# **The other way to discretise this frame.** Everything above puts velocity on the nodes.
# Notebook `27` puts it in the cells and takes the mesh velocity from a Riemann solver at
# each node instead — which needs no artificial viscosity at all, gets total energy
# conservation from flux form rather than from the §2 identity, and costs a factor of four
# in accuracy on this very problem. It is the other half of the exam question.
#
# The last row is an underrated advantage: a Lagrangian mesh automatically refines where
# material is compressed, which is usually where the physics is. The row above it is why
# nobody uses pure Lagrangian hydrodynamics for anything but one-dimensional problems and
# short two-dimensional ones.
#
# **The resolution** is ALE: take a Lagrangian step, and whenever the mesh gets bad, move
# the nodes back somewhere sensible and transfer the solution onto the new mesh. Both halves
# of that are notebook `19`.

# %% [markdown]
# ## 9. Exercises
#
# 1. The timestep of §2 limits the acoustic CFL but not the rate of volume change. Add
#    $\Delta t < C\,V_c / |\Delta u_c|$ and re-run §7b with $q \times 4$ at Courant 0.25.
#    Does it now survive? Which of the two limits is active in the Noh problem?
# 2. Replace Kuropatenko's $q$ with the von Neumann-Richtmyer form
#    $q = c_2 \rho (\Delta u)^2$ and find the $c_2$ that minimises the $L_1$ error on Sod.
#    Then check that value against the two rarefactions test. Does one coefficient serve
#    both?
# 3. Build the "compatible" check as a runtime assertion: after every step, verify that
#    $\Delta\text{KE} + \Delta\text{IE} = 0$ to round-off, and make it fail by changing the
#    node masses from half-sums to, say, a volume-weighted average. Which of the three
#    choices in §2 does the identity actually need?
# 4. The Noh spike of §7c does not converge. Try the standard remedies — a smaller viscosity
#    coefficient, an artificial heat flux term, a sub-zonal pressure correction — and
#    measure which of them reduces the 5.7% peak error without ruining the plateau.
#
# ## 10. References
#
# - Kuchařík, *Fluid Simulations of Laser-Produced Plasmas* (`refs/PF2/main.pdf`) — the
#   staggered Lagrangian discretisation, compatibility, and the timestep of §2.
# - Caramana, Burton, Shashkov, Whalen, *The construction of compatible hydrodynamics
#   algorithms utilizing conservation of total energy*, J. Comput. Phys. 146 (1998) 227 —
#   the compatibility argument of §2 and §7a, in full.
# - Caramana, Shashkov, Whalen, *Formulations of artificial viscosity for multi-dimensional
#   shock wave computations*, J. Comput. Phys. 144 (1998) 70 — the viscosity of §2.
# - Kuropatenko, in *Difference Methods for Solutions of Problems of Mathematical Physics*,
#   AMS 1967 — the viscosity modulus itself.
# - Noh, *Errors for calculations of strong shocks using an artificial viscosity and an
#   artificial heat flux*, J. Comput. Phys. 72 (1987) 78 — the wall-heating error of §7c,
#   including the remedies in exercise 4.
# - Benson, *Computational methods in Lagrangian and Eulerian hydrocodes*,
#   Comput. Methods Appl. Mech. Eng. 99 (1992) 235 — a survey of the whole trade-off table.
# - Reference implementation: `refs/PF2/lagr_stag.m`.
# - Implementation: `shared/cfphys/hydro/lagrange.py`.
