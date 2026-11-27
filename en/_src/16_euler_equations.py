# %% [markdown]
# # 16 — The Euler equations
#
# **What this method is for.** Notebooks `12`–`15` discretised one equation at a time:
# a scalar diffusion equation, a scalar conservation law, a scalar Poisson problem, a
# linear pair of Maxwell curls. The Euler equations are the first *nonlinear system* —
# three coupled conservation laws, in which the waves interact, steepen, and break.
#
# They describe an ideal fluid: no viscosity, no conduction, no dissipation of any kind.
# That sounds like a simplification and is in fact what makes them hard. With no
# dissipation there is nothing to stop a smooth initial condition from developing a true
# discontinuity in finite time, and nothing physical to set the width of that
# discontinuity. Every method in this notebook is, one way or another, a decision about
# what to put there instead.
#
# This is also the point where theory stops being optional. The Euler system has an exact
# solution for one particular initial condition — the **Riemann problem**, a single jump —
# and that solution is the yardstick for everything that follows. Notebooks `17`–`21` all
# solve these same three equations; they differ only in what the mesh does.
#
# **Read before:** `03_fields_continuum` §5–§7 (conservation laws, characteristics, why
# shocks form), `13_fvm` (flux form, conservation, Godunov's theorem).
# **Next:** `17_unstructured_meshes`, then `18_lagrangian_hydro` solves the same system on
# a mesh that moves with the fluid.

# %%
import time

import numpy as np
import matplotlib.pyplot as plt

from cfphys.hydro import (SCHEMES, cfl_timestep, conservative, euler_solve,
                          exact_solution, godunov, primitive, riemann_init, star_pressure)
from cfphys.util import use_style

use_style()
GAMMA = 1.4

# %% [markdown]
# ## 2. Theory
#
# ### The system
#
# Conservation of mass, momentum and total energy, with no dissipative terms at all:
#
# $$\frac{\partial}{\partial t}
# \begin{pmatrix}\rho \\ \rho u \\ \rho E\end{pmatrix}
# + \frac{\partial}{\partial x}
# \begin{pmatrix}\rho u \\ \rho u^2 + p \\ u(\rho E + p)\end{pmatrix} = 0 ,
# \qquad E = \varepsilon + \tfrac{1}{2}u^2$$
#
# Three equations, four unknowns $(\rho, u, p, \varepsilon)$. The system is **not closed**
# until physics outside the conservation laws supplies an **equation of state**
# $p = P(\rho, \varepsilon)$. For an ideal gas
#
# $$p = (\gamma - 1)\,\rho\,\varepsilon$$
#
# and that is the only closure used in this notebook. Notebook `21` takes the closure
# itself seriously, which is where real materials come in.
#
# ### Three waves, two of them nonlinear
#
# Write the system as $\mathbf{u}_t + A(\mathbf{u})\,\mathbf{u}_x = 0$. The Jacobian $A$
# has three real eigenvalues
#
# $$\lambda_1 = u - a,\qquad \lambda_2 = u, \qquad \lambda_3 = u + a,
# \qquad a = \sqrt{\gamma p / \rho}$$
#
# so the system is **hyperbolic** and information travels at three finite speeds. Real and
# distinct eigenvalues is exactly the structural fact that makes an explicit time step
# possible at all, and the largest of them sets the CFL limit.
#
# The three waves are not alike:
#
# | Wave | Speed | Character | Jumps across it |
# |---|---|---|---|
# | 1 — acoustic | $u - a$ | **nonlinear**: shock or rarefaction | $\rho$, $u$, $p$ |
# | 2 — entropy | $u$ | **linearly degenerate**: contact discontinuity | $\rho$ only |
# | 3 — acoustic | $u + a$ | **nonlinear**: shock or rarefaction | $\rho$, $u$, $p$ |
#
# The middle wave is the one to watch. Across it the pressure and the velocity are
# continuous and only the density jumps — so it carries no restoring force, never steepens
# and never spreads. Physically it is a material interface. It is also the feature that
# numerical methods damage most, as §7 measures.
#
# ### The Riemann problem, and why it is the whole subject
#
# Take two constant states separated by a single jump at $x = x_0$:
#
# $$\mathbf{u}(x, 0) = \begin{cases}\mathbf{u}_L & x < x_0\\ \mathbf{u}_R & x > x_0\end{cases}$$
#
# This has no length scale, so the solution can only depend on $\xi = (x - x_0)/t$: it is
# **self-similar**, and it can be written down exactly. Between the two acoustic waves
# there is a "star" region in which $p$ and $u$ take single values $p^*$ and $u^*$ found
# from one scalar nonlinear equation,
#
# $$f_L(p^*) + f_R(p^*) + (u_R - u_L) = 0$$
#
# where each $f_K$ is a shock relation if $p^* > p_K$ and a rarefaction relation
# otherwise. Newton's method solves it in a handful of iterations, and
# `cfphys.hydro.star_pressure` does exactly that.
#
# Two reasons this matters far beyond one tidy test case:
#
# 1. It is the **only exact solution available** for a problem containing a shock, so it is
#    the only way to tell a scheme's error from its author's optimism.
# 2. Godunov's insight: *every* finite volume cell face is a little Riemann problem between
#    the two cell averages either side. Solve it (or approximate it) and you have a flux.
#    The entire finite volume family in §3 is built on this.

# %% [markdown]
# ## 3. The core algorithm
#
# Four schemes, all written as a flux-form update of the same state array. The first two
# are two-step finite difference schemes, which is how this was done before 1959; the last
# two are Godunov finite volume schemes.
#
# **Lax-Friedrichs** — average the neighbours, then correct by the flux difference. The
# averaging is a large artificial diffusion, which is also why it never oscillates.
#
# **Richtmyer two-step Lax-Wendroff** — the same predictor, but the corrector keeps
# $u_j$ instead of the average. Second order, and no longer monotone.
#
# **HLL** — assume the exact Riemann fan can be replaced by *two* waves with speeds
# $s_L, s_R$ and one constant state between them. Integrating the conservation law over
# that fan gives the flux without any iteration:
#
# $$F^{\text{HLL}} = \frac{s_R F_L - s_L F_R + s_L s_R (\mathbf{u}_R - \mathbf{u}_L)}{s_R - s_L}$$
#
# **HLLC** — the same, plus the contact wave at speed $s^*$, so the fan has *three* waves
# and two intermediate states. The extra 15 lines buy the middle wave back.

# %%
print("exact Riemann solver, checked against Toro table 4.1 test 1")
ps, us = star_pressure((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), GAMMA)
print(f"  classic Sod   p* = {ps:.5f}   u* = {us:.5f}")
print(f"  published     p* = 0.30313   u* = 0.92745")
ps, us = star_pressure((1.0, 0.75, 1.0), (0.125, 0.0, 0.1), GAMMA)
print(f"\nthe course's Sod variant (u_L = 0.75):")
print(f"  p* = {ps:.5f}   u* = {us:.5f}   -> contact at x = 0.3 + {us:.4f} t")

# %% [markdown]
# Five digits of agreement with a published reference solution. From here on, "exact"
# means this, and every error quoted below is measured against it.

# %% [markdown]
# ## 4. Minimal example: the Sod shock tube
#
# One jump, four schemes, the exact solution underneath. The initial condition is
# Kuchařík's variant of Sod's test, with the left state already moving at $u_L = 0.75$.

# %%
N = 201
x, U0, T_END = riemann_init("sod", N, GAMMA)
dx = x[1] - x[0]

results = {}
for name in ("lf", "lw", "hll", "hllc"):
    results[name], steps = euler_solve(U0, GAMMA, dx, T_END, scheme=name, courant=0.4)
rho_e, u_e, e_e, p_e = exact_solution("sod", x, T_END, GAMMA)

fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
labels = {"lf": "Lax-Friedrichs", "lw": "Lax-Wendroff", "hll": "HLL", "hllc": "HLLC"}
for ax, (idx, title, ref) in zip(axes.ravel(), [
        (0, "density", rho_e), (1, "velocity", u_e),
        (2, "pressure", p_e), (3, "specific internal energy", e_e)]):
    ax.plot(x, ref, "k-", lw=2.5, alpha=0.35, label="exact")
    for name, U in results.items():
        q = primitive(U, GAMMA)[[0, 1, 3, 2][idx]]
        ax.plot(x, q, lw=1.2, label=labels[name])
    ax.set_title(f"{title},  t = {T_END}")
axes[0, 0].legend(fontsize=8)
for ax in axes[1]:
    ax.set_xlabel("x")
fig.suptitle("Sod shock tube: rarefaction (left), contact (middle), shock (right)")
fig.tight_layout()
plt.show()

# %% [markdown]
# Reading left to right: a rarefaction fan spreading leftward, a contact discontinuity
# where only the density jumps, and a shock. All four schemes put all three features in
# the right place — the conservative form guarantees the shock speed, as `13` §7 showed.
# They differ entirely in how much they smear and whether they ring.

# %% [markdown]
# ## 5. Behaviour: error, oscillation, positivity

# %%
mask = (x > 0.05) & (x < 0.95)        # exclude the free boundaries


def l1_density(U, name="sod", xs=None, t=None):
    xs = x if xs is None else xs
    ref = exact_solution(name, xs, T_END if t is None else t, GAMMA)[0]
    m = (xs > 0.05) & (xs < 0.95)
    return float(np.sum(np.abs(U[m, 0] - ref[m])) * (xs[1] - xs[0]))


print(f"{'scheme':16s} {'L1 (rho)':>10s} {'TV(rho)':>9s} {'min rho':>10s} {'min p':>10s}")
for name, U in results.items():
    rho, _, _, p, _ = primitive(U, GAMMA)
    print(f"{labels[name]:16s} {l1_density(U):10.3e} "
          f"{np.sum(np.abs(np.diff(rho))):9.4f} {rho.min():10.4f} {p.min():10.4f}")
print(f"{'exact':16s} {0.0:10.3e} {np.sum(np.abs(np.diff(rho_e))):9.4f} "
      f"{rho_e.min():10.4f} {p_e.min():10.4f}")

# %% [markdown]
# Lax-Wendroff has the lowest error and the **largest total variation** — 1.55 against the
# exact solution's 0.875. That excess is oscillation: it is second order and it is paying
# for the accuracy with overshoot, exactly as Godunov's theorem (`13` §2) requires of any
# linear second-order scheme.
#
# Lax-Friedrichs has the right total variation and three times the error of Lax-Wendroff.
# Its averaging step is a diffusion of size $\mathcal{O}(\Delta x^2/\Delta t)$, which
# smooths everything indiscriminately.
#
# The two Godunov schemes sit in between with monotone profiles. On this test HLL and HLLC
# are nearly identical; §7 isolates the case where they are not.

# %% [markdown]
# ## 6. Convergence: a discontinuity caps the order
#
# A first-order scheme is first order on *smooth* data. Sod's solution contains a shock
# and a contact, and across a discontinuity the error of any scheme is $\mathcal{O}(1)$
# over a smeared region of width $\mathcal{O}(\Delta x^q)$ — so the $L_1$ error falls much
# more slowly than the nominal order.

# %%
sizes = (101, 201, 401, 801, 1601)
errs = {name: [] for name in labels}
for n in sizes:
    xs, Us, _ = riemann_init("sod", n, GAMMA)
    h = xs[1] - xs[0]
    for name in labels:
        Un, _ = euler_solve(Us, GAMMA, h, T_END, scheme=name, courant=0.4)
        errs[name].append(l1_density(Un, xs=xs))

print(f"{'scheme':16s} " + "".join(f"{n:>11d}" for n in sizes) + "    observed order")
for name, e in errs.items():
    orders = [np.log2(e[i] / e[i + 1]) for i in range(len(e) - 1)]
    print(f"{labels[name]:16s} " + "".join(f"{v:11.3e}" for v in e)
          + "    " + " ".join(f"{o:.3f}" for o in orders))

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for name, e in errs.items():
    ax.loglog(sizes, e, "o-", label=labels[name])
ref = np.array(sizes, dtype=float)
ax.loglog(sizes, errs["hll"][0] * (ref / ref[0]) ** -1.0, "k--", lw=1, label=r"order 1")
ax.loglog(sizes, errs["hll"][0] * (ref / ref[0]) ** -0.5, "k:", lw=1, label=r"order 1/2")
ax.set(xlabel="cells", ylabel=r"$L_1$ error in density",
       title="Sod: every scheme converges at well under its nominal order")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# Nobody reaches their nominal order. The Godunov schemes, nominally first order, measure
# about **0.61**; Lax-Wendroff, nominally second order, measures about **0.72**. Both sit
# between the $1/2$ and $1$ reference lines.
#
# This is not a bug and not a failure of the implementation. For a linear discontinuity a
# monotone first-order scheme has $L_1$ error $\mathcal{O}(\Delta x^{1/2})$, and that term
# dominates everything else on the mesh. Three consequences worth carrying forward:
#
# - **Measuring order on discontinuous data tells you almost nothing** about a scheme's
#   accuracy on smooth data. Verify order on a smooth problem, then test shocks separately.
# - **High-order schemes buy much less than their label suggests** near a shock. The
#   payoff is in the smooth regions, which is most of a real simulation.
# - The ranking by error (`lw` < `hllc` ≲ `hll` < `lf`) is stable across the whole
#   refinement range even though the slopes are all similar — so the comparison is
#   meaningful even where the order is not.

# %% [markdown]
# ## 7. Failure modes
#
# ### 7a. The CFL number is not a property of your initial data
#
# The stability limit is $\Delta t \max(|u| + a) / \Delta x \le 1$. The obvious mistake is
# to evaluate $\max(|u| + a)$ once, at $t = 0$, and keep that step for the whole run. As
# the shock forms, the fastest wave speeds up — so a step that was comfortably stable
# becomes unstable without anything in the code changing.

# %%
_, u_init, _, _, a_init = primitive(U0, GAMMA)
dt_unit = dx / np.max(np.abs(u_init) + a_init)        # CFL = 1 at t = 0, nominally

print(f"{'requested CFL':>14s} {'steps':>7s} {'peak actual CFL':>17s} {'survived':>10s}")
for C in (0.4, 0.7, 0.8, 0.9, 1.0):
    Uc, dt, t, peak, alive = U0.copy(), C * dt_unit, 0.0, 0.0, True
    n_steps = 0
    with np.errstate(all="ignore"):
        while t < T_END:
            _, uu, _, _, aa = primitive(Uc, GAMMA)
            peak = max(peak, float(dt * np.max(np.abs(uu) + aa) / dx))
            Uc = godunov(Uc, GAMMA, dx, min(dt, T_END - t), "hll")
            t += dt
            n_steps += 1
            if not np.all(np.isfinite(Uc)):
                alive = False
                break
    print(f"{C:14.1f} {n_steps:7d} {peak:17.3f} {str(alive):>10s}")

# %% [markdown]
# The run requested at CFL 0.7 actually reaches **0.995** — the fastest wave in the
# problem ends up 42% faster than anything present in the initial condition. Request 0.8
# and the true CFL passes 1.4 and the solution diverges within 34 steps.
#
# The fix is one line and it is why `euler_solve` recomputes `cfl_timestep` every cycle.
# The cost is one extra pass over the state array per step; the alternative is a run that
# is stable on the test problem and blows up on the one you care about.
#
# ### 7b. Second order without a limiter dies on hard data
#
# Sod is a gentle test. Three standard harder ones: two strong rarefactions that pull a
# near-vacuum open in the middle, the Noh problem (two cold streams colliding), and a
# thousand-fold pressure jump.

# %%
print(f"{'test':15s} {'scheme':16s} {'steps':>6s} {'min rho':>12s} {'min p':>12s}")
for test in ("rarefactions", "noh", "explosion"):
    xs, Us, t_end = riemann_init(test, 201, GAMMA)
    h = xs[1] - xs[0]
    for name in ("lw", "hllc"):
        with np.errstate(all="ignore"):
            Un, n_steps = euler_solve(Us, GAMMA, h, t_end, scheme=name, courant=0.25)
        if np.all(np.isfinite(Un)):
            rho, _, _, p, _ = primitive(Un, GAMMA)
            print(f"{test:15s} {labels[name]:16s} {n_steps:6d} "
                  f"{rho.min():12.4e} {p.min():12.4e}")
        else:
            print(f"{test:15s} {labels[name]:16s} {n_steps:6d} "
                  f"{'crashed':>12s} {'crashed':>12s}")

# %% [markdown]
# Lax-Wendroff fails on **all three**, in 11 steps on the rarefaction test. The mechanism
# is always the same: an overshoot drives the density or the pressure negative, the sound
# speed $\sqrt{\gamma p / \rho}$ becomes `nan`, and the next step propagates it everywhere.
#
# HLLC survives all three with strictly positive density and pressure. It is only first
# order, and first order that still runs beats second order that does not. This is the
# practical argument for the limiter machinery of `13` §3: it is what lets you keep second
# order *and* positivity.
#
# ### 7c. Where HLL and HLLC actually differ
#
# On Sod they were indistinguishable. Here is the case that separates them: a **stationary
# contact discontinuity** — uniform pressure, zero velocity, a density jump. The exact
# solution is that nothing happens, forever.

# %%
Nc = 201
xc = np.linspace(0.0, 1.0, Nc)
hc = xc[1] - xc[0]
rho_c = np.where(xc > 0.5, 0.125, 1.0)

print(f"{'scheme':16s} {'u = 0':>22s} {'u = 0.5':>22s}")
print(f"{'':16s} {'L1':>11s}{'cells':>11s} {'L1':>11s}{'cells':>11s}")
for name in labels:
    row = []
    for u_adv in (0.0, 0.5):
        Uc0 = conservative(rho_c, np.full(Nc, u_adv), np.ones(Nc), GAMMA)
        Un, _ = euler_solve(Uc0, GAMMA, hc, 0.4, scheme=name, courant=0.4)
        exact = np.where(xc > 0.5 + u_adv * 0.4, 0.125, 1.0)
        m = (xc > 0.1) & (xc < 0.9)
        frac = (Un[:, 0] - 0.125) / 0.875
        row += [float(np.sum(np.abs(Un[m, 0] - exact[m])) * hc),
                int(((frac > 0.02) & (frac < 0.98)).sum())]
    print(f"{labels[name]:16s} {row[0]:11.3e}{row[1]:11d} {row[2]:11.3e}{row[3]:11d}")

# %% [markdown]
# For the stationary contact HLLC is **exact — $L_1 = 0$, not one cell smeared** — while
# HLL spreads it over 50 cells. HLL's two-wave fan has no state that can represent a jump
# in density alone, so it diffuses one. HLLC's third wave is precisely that state.
#
# (Lax-Wendroff is also exact here, for a different reason: the solution is steady, so its
# anti-diffusive correction has nothing to correct. Move the contact and it smears again.)
#
# Once the contact moves at $u = 0.5$ the advantage mostly evaporates — 25 cells against
# HLL's 50, so still a factor of two, but no longer exact. Being exact for the *stationary*
# case is not a curiosity: in a multi-material simulation (`20`) the interfaces you care
# about are often nearly at rest in the frame of the mesh.
#
# ### 7d. The free boundary is a lie that works until it doesn't
#
# Every scheme here uses zero-gradient ends, copying the first interior value outward. That
# is a decent non-reflecting condition *while the solution near the boundary is constant*.
# As soon as a wave reaches the edge it partially reflects, and nothing warns you. All the
# runs above stop before that happens — which is why `RIEMANN` carries a per-test `t_end`
# rather than letting you pick one.

# %% [markdown]
# ## 8. Cost and comparison

# %%
xb, Ub, _ = riemann_init("sod", 4001, GAMMA)
hb = xb[1] - xb[0]
dtb = cfl_timestep(Ub, GAMMA, hb, 0.4)
print(f"{'scheme':16s} {'us / step':>11s} {'ns / cell':>11s} {'relative':>10s}")
base = None
for name in labels:
    fn = SCHEMES[name]
    fn(Ub, GAMMA, hb, dtb)
    t0 = time.perf_counter()
    for _ in range(40):
        fn(Ub, GAMMA, hb, dtb)
    dt_wall = (time.perf_counter() - t0) / 40
    base = base or dt_wall
    print(f"{labels[name]:16s} {dt_wall * 1e6:11.1f} {dt_wall / len(xb) * 1e9:11.1f} "
          f"{dt_wall / base:10.2f}x")

# %% [markdown]
# | | Lax-Friedrichs | Lax-Wendroff | HLL | HLLC |
# |---|---|---|---|---|
# | Order (smooth) | 1 | 2 | 1 | 1 |
# | Monotone | **yes** | no | **yes** | **yes** |
# | Positivity preserving | **yes** | no | **yes** | **yes** |
# | Resolves the contact | no | yes | no | **yes** |
# | Riemann solve needed | no | no | 2 waves | 3 waves |
# | Relative cost | 1.0 | ~0.9 | ~1.6 | ~2.1 |
#
# HLLC costs about twice a Lax-Friedrichs step (the exact ratio moves by 10–20% between
# runs; the ordering does not) and is worth it every time. The comparison that matters is
# error per unit work: from §6, Lax-Friedrichs needs around 1,601 cells to match HLLC's
# error at 201 — eight times the cells and eight times the steps, so **64 times the work**,
# to save a factor of two per step.
#
# **What is still missing.** Every scheme here is first order except the one that crashes.
# Real codes combine a Riemann solver with the limited reconstruction of `13`: MUSCL-Hancock
# or higher, giving second order on smooth data *and* positivity. That is the standard
# modern Eulerian hydrocode, and the remaining notebooks take a different route — move the
# mesh instead (`18`), so there is no advection error to limit in the first place.

# %% [markdown]
# ## 9. Exercises
#
# 1. The exact solver returns $p^*$ for *any* pair of states. Find numerically where it
#    stops being able to: hold $\rho_L = \rho_R = 1$, $p_L = p_R = 1$ and increase
#    $u_R - u_L$ until a vacuum opens between the rarefactions. Compare your threshold
#    with the analytic condition $u_R - u_L \ge 2(a_L + a_R)/(\gamma - 1)$.
# 2. Implement MUSCL-Hancock on top of `hllc_flux`: reconstruct limited linear profiles in
#    each cell (reuse `LIMITERS` from `cfphys.pde`), evaluate the flux from the face
#    values, and advance with a two-stage Runge-Kutta. Does the measured order on Sod
#    improve? Does it on a *smooth* problem, such as an acoustic pulse?
# 3. §7c showed HLLC is exact for a stationary contact. Is it exact for a stationary
#    *shock*? Construct one from the Rankine-Hugoniot conditions and find out.
# 4. Add the Roe flux, which linearises the system about a specially averaged state. Where
#    does it beat HLLC, and what happens to it on the Noh test? (Roe's solver is famously
#    not positivity preserving — predict the failure before you run it.)
#
# ## 10. References
#
# - Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed., Springer
#   2009 — ch. 4 (the exact Riemann solver, and table 4.1 whose test 1 §3 reproduces),
#   ch. 10 (HLL and HLLC).
# - Kuchařík, *Fluid Simulations of Laser-Produced Plasmas* (`refs/PF2/main.pdf`) — the
#   Euler system and its eigenstructure, pp. 3–8.
# - Kuchařík, *CFD* (`refs/PF2/cfd.pdf`), Czech version `cfd_cz.pdf` — the Eulerian
#   schemes of §3.
# - Scherer, *Computational Physics*, 3rd ed. — ch. 19 (advection and conservation laws).
# - Godunov, Mat. Sbornik 47 (1959) 271 — the finite volume idea of §2.
# - Harten, Lax, van Leer, *SIAM Review* 25 (1983) 35 — the HLL flux.
# - Toro, Spruce, Speares, *Shock Waves* 4 (1994) 25 — the contact wave restored (HLLC).
# - Reference implementation: `refs/PF2/eul.m`.
# - Implementation: `shared/cfphys/hydro/euler.py`.
