# %% [markdown]
# # 13 — Finite volumes and flux limiters
#
# **What this method is for.** Notebook `12` ended on a warning: finite differences
# discretise the *differential* form of a PDE, which assumes the solution is differentiable.
# Shocks form from smooth data in finite time (`03_fields_continuum` §7), and at a shock
# there is no derivative to approximate. Applied blindly, a difference scheme converges to a
# discontinuity travelling at the **wrong speed** — and no amount of mesh refinement fixes
# it.
#
# Finite volumes solve this by changing what is stored and what is updated. Instead of point
# values and derivatives, keep **cell averages** and update them with **fluxes across faces**.
# Conservation then holds by construction, exactly, on any mesh — and the method extends
# naturally to the unstructured meshes of `17` and the hydrodynamics of `16`–`21`.
#
# **Read before:** `01_math_toolkit` §5 (Gauss's theorem), `03_fields_continuum` §5, §7
# (conservation laws, why shocks form), `12_fdm` (stability and order).
# **Next:** `16_euler_equations` applies all of this to a real system of conservation laws.

# %%
import numpy as np
import matplotlib.pyplot as plt

from cfphys.pde import LIMITERS, advect_fv, burgers_fv, total_variation
from cfphys.util import observed_order, use_style

use_style()

# %% [markdown]
# ## 2. Theory
#
# ### Cell averages and fluxes
#
# Start from the integral form of a conservation law over one cell
# $[x_{j-1/2}, x_{j+1/2}]$ — the honest form, which needs no differentiability:
#
# $$\frac{\mathrm{d}}{\mathrm{d}t}\int_{x_{j-1/2}}^{x_{j+1/2}} u\,\mathrm{d}x
# = f\!\left(u(x_{j-1/2})\right) - f\!\left(u(x_{j+1/2})\right)$$
#
# Define the **cell average** $\bar u_j = \frac{1}{\Delta x}\int_{\text{cell}} u\,\mathrm{d}x$
# and the update becomes exact:
#
# $$\bar u_j^{\,n+1} = \bar u_j^{\,n} - \frac{\Delta t}{\Delta x}\left(F_{j+1/2} - F_{j-1/2}\right)$$
#
# **This is conservative by construction.** The flux $F_{j+1/2}$ leaving cell $j$ is the same
# number entering cell $j+1$, so summing over all cells makes the interior terms cancel —
# the sum telescopes. Total mass changes only through the domain boundary, to round-off,
# regardless of how badly $F$ approximates the true flux.
#
# That last clause is the important one. Accuracy depends on $F$; **conservation does not**.
#
# ### Why conservation is not merely tidy
#
# The Lax-Wendroff theorem: if a conservative scheme converges, it converges to a weak
# solution of the conservation law — which means it satisfies the Rankine-Hugoniot jump
# condition, so shocks move at the right speed:
#
# $$s = \frac{f(u_R) - f(u_L)}{u_R - u_L}$$
#
# A non-conservative scheme has no such guarantee. It is consistent, stable and convergent,
# and it converges to the wrong thing. §7 shows it.
#
# ### Godunov's theorem, and why limiters exist
#
# Two desirable properties:
#
# - **Second-order accurate** — errors fall as $\mathcal{O}(\Delta x^2)$ on smooth solutions.
# - **Monotonicity-preserving** — no new extrema; no overshoot at a discontinuity.
#
# **Godunov's theorem (1959):** a *linear* scheme cannot have both. First-order upwind is
# monotone but smears; Lax-Wendroff is second order but oscillates. There is no linear way
# out.
#
# The escape is to be **nonlinear**: make the scheme's coefficients depend on the solution.
# Write the flux as the low-order one plus a correction, and switch the correction off where
# the solution is rough:
#
# $$F_{j+1/2} = \underbrace{a\bar u_j}_{\text{upwind}}
# + \underbrace{\tfrac{1}{2}a(1 - \nu)\,\varphi(r_j)\,(\bar u_{j+1} - \bar u_j)}_{\text{anti-diffusive correction}}$$
#
# with $\nu = a\Delta t/\Delta x$ the Courant number and
#
# $$r_j = \frac{\bar u_j - \bar u_{j-1}}{\bar u_{j+1} - \bar u_j}$$
#
# a **smoothness ratio** — near 1 where the solution is smooth, far from 1 or negative at an
# extremum. The **limiter** $\varphi(r)$ decides how much correction to allow:
#
# | $\varphi$ | Scheme |
# |---|---|
# | $0$ | first-order upwind |
# | $1$ | Lax-Wendroff |
# | $\max(0, \min(1, r))$ | minmod — most diffusive limiter |
# | $(r + \lvert r\rvert)/(1 + \lvert r\rvert)$ | van Leer — smooth, a good default |
# | $\max(0, \min(2r, 1), \min(r, 2))$ | superbee — sharpest, can over-steepen |
#
# For second-order accuracy $\varphi(1) = 1$; for the TVD property $\varphi$ must lie inside
# Sweby's region, and $\varphi(r) = 0$ for $r \le 0$ (at an extremum, revert to upwind).
#
# ### Total variation
#
# The formal statement of "no new wiggles":
#
# $$TV(u) = \sum_j \left|u_{j+1} - u_j\right|$$
#
# A scheme is **TVD** if $TV(u^{n+1}) \le TV(u^n)$. Since oscillations increase total
# variation, TVD implies no spurious oscillations. It is one number, trivial to compute, and
# it is the standard diagnostic — §5 uses it as a pass/fail test.

# %% [markdown]
# ## 3. The core algorithm
#
# From `cfphys/pde/fvm.py`. Everything above reduces to the two lines computing `flux` and
# the update.

# %%
def advect_fv_inline(u, a, dt, dx, steps, limiter="minmod"):
    """Flux-limited finite volume advection, periodic, a > 0."""
    u = u.copy()
    phi = LIMITERS[limiter]
    nu = a * dt / dx
    for _ in range(steps):
        du = np.roll(u, -1) - u                       # jump across face j+1/2
        r = (u - np.roll(u, 1)) / np.where(np.abs(du) < 1e-12, 1e-12, du)

        flux = a * u + 0.5 * a * (1.0 - nu) * phi(r) * du      # upwind + limited correction
        u = u - dt / dx * (flux - np.roll(flux, 1))            # the conservative update
    return u


r_grid = np.linspace(-1, 3, 400)
fig, ax = plt.subplots()
for name in ("minmod", "vanleer", "mc", "superbee"):
    ax.plot(r_grid, LIMITERS[name](r_grid), lw=1.4, label=name)
ax.fill_between(r_grid, np.minimum(2 * np.maximum(r_grid, 0), 2),
                np.maximum(0, np.minimum(np.minimum(r_grid, 1) * 0 + 1, 2 * np.maximum(r_grid, 0))),
                color="C2", alpha=0.12, label="Sweby TVD region")
ax.plot(1, 1, "ko", ms=6)
ax.annotate("$\\varphi(1) = 1$:\nsecond order", xy=(1, 1), xytext=(1.5, 0.35), fontsize=8,
            arrowprops=dict(arrowstyle="->", lw=1))
ax.set(xlabel="smoothness ratio $r$", ylabel="$\\varphi(r)$", xlim=(-1, 3), ylim=(-0.1, 2.3),
       title="Limiter functions")
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# Every limiter passes through $(1, 1)$ — smooth solution, full second-order correction —
# and every one goes to zero for $r \le 0$, which is an extremum. The spread between them is
# how aggressively they trust a one-sided gradient.

# %% [markdown]
# ## 4. Minimal example: advecting a square wave
#
# The hardest easy problem. A square pulse translating at constant speed should come back
# unchanged after one period. Every scheme fails in its own characteristic way.

# %%
n = 400
x = np.linspace(0.0, 1.0, n, endpoint=False)
dx = x[1] - x[0]
a_speed = 1.0
dt = 0.4 * dx
steps_one_period = int(round(1.0 / (a_speed * dt)))

u0 = (np.abs(x - 0.3) < 0.1).astype(float)

fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(x, u0, "k--", lw=1.4, label="exact (after one period)")
for name, colour in (("zero", "C0"), ("none", "C3"), ("minmod", "C1"), ("superbee", "C2")):
    u = advect_fv(u0, a_speed, dt, dx, steps_one_period, limiter=name)
    label = {"zero": "upwind ($\\varphi = 0$)", "none": "Lax-Wendroff ($\\varphi = 1$)"}.get(name, name)
    ax.plot(x, u, color=colour, lw=1.2, label=label)
ax.set(xlabel="$x$", ylabel="$u$", title=f"One full period, {steps_one_period} steps, $\\nu$ = 0.4")
ax.legend(fontsize=8)
plt.show()

print(f"{'scheme':>12}{'mass error':>14}{'TV':>8}{'min':>10}{'max':>9}")
print(f"{'exact':>12}{0.0:>14.2e}{total_variation(u0):>8.2f}{0.0:>10.4f}{1.0:>9.4f}")
for name in ("zero", "none", "minmod", "vanleer", "mc", "superbee"):
    u = advect_fv(u0, a_speed, dt, dx, steps_one_period, limiter=name)
    print(f"{name:>12}{abs(u.sum() - u0.sum()) / u0.sum():>14.2e}{total_variation(u):>8.2f}"
          f"{u.min():>10.4f}{u.max():>9.4f}")

# %% [markdown]
# Read the table rather than the picture.
#
# - **Mass error is $10^{-15}$ for every scheme**, including the badly oscillating one. That
#   is conservation by construction: it has nothing to do with accuracy.
# - **Upwind** keeps $TV$ and stays in $[0, 1]$, but the pulse has smeared badly.
# - **Lax-Wendroff** nearly doubles the total variation and produces values below 0 and
#   above 1 — a negative density, from a linear advection equation.
# - **Every limiter** keeps $TV$ at exactly its initial value and the solution inside
#   $[0, 1]$, while staying far sharper than upwind. That is Godunov's theorem being evaded
#   by nonlinearity.

# %% [markdown]
# ## 5. Total variation as a pass/fail test
#
# Track $TV$ step by step. A TVD scheme's curve never rises.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
sample_steps = np.arange(0, steps_one_period + 1, 25)
for name, colour in (("zero", "C0"), ("none", "C3"), ("minmod", "C1"), ("superbee", "C2")):
    tvs = [total_variation(advect_fv(u0, a_speed, dt, dx, int(s), limiter=name))
           for s in sample_steps]
    axes[0].plot(sample_steps, tvs, color=colour, lw=1.3, label=name)
axes[0].axhline(total_variation(u0), color="k", ls=":", lw=1, label="initial TV")
axes[0].set(xlabel="step", ylabel="$TV(u)$", title="Total variation over time")
axes[0].legend(fontsize=8)

u_lw = advect_fv(u0, a_speed, dt, dx, steps_one_period, limiter="none")
u_mm = advect_fv(u0, a_speed, dt, dx, steps_one_period, limiter="minmod")
axes[1].plot(x, u0, "k--", lw=1, label="exact")
axes[1].plot(x, u_lw, color="C3", lw=1.1, label="Lax-Wendroff")
axes[1].plot(x, u_mm, color="C1", lw=1.3, label="minmod")
axes[1].axhspan(-0.3, 0.0, color="crimson", alpha=0.12)
axes[1].axhspan(1.0, 1.3, color="crimson", alpha=0.12)
axes[1].set(xlabel="$x$", ylabel="$u$", xlim=(0.15, 0.55), ylim=(-0.3, 1.3),
            title="Overshoot, close up")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Convergence: order on smooth data
#
# Limiters cost accuracy at extrema — they clip them — so the measured order on a *smooth*
# problem is the honest test of whether the second-order correction is working.

# %%
def smooth_error(n_cells, limiter, periods=1.0):
    xs = np.linspace(0.0, 1.0, n_cells, endpoint=False)
    dxs = xs[1] - xs[0]
    dts = 0.4 * dxs
    steps_s = int(round(periods / dts))
    u_init = np.sin(2 * np.pi * xs)
    u_end = advect_fv(u_init, 1.0, dts, dxs, steps_s, limiter=limiter)
    exact = np.sin(2 * np.pi * (xs - steps_s * dts))
    return np.abs(u_end - exact).mean()


cells = np.array([50, 100, 200, 400, 800])
dxs_c = 1.0 / cells

fig, ax = plt.subplots()
print(f"{'limiter':>12}{'measured order':>18}")
for name, colour in (("zero", "C0"), ("none", "C3"), ("minmod", "C1"), ("vanleer", "C4"),
                     ("mc", "C5"), ("superbee", "C2")):
    errs = np.array([smooth_error(int(c), name) for c in cells])
    ax.loglog(dxs_c, errs, "o-", color=colour, ms=4, label=name)
    print(f"{name:>12}{observed_order(dxs_c, errs):>18.3f}")
ax.loglog(dxs_c, 0.5 * dxs_c, "k--", lw=1, label="$\\mathcal{O}(\\Delta x)$")
ax.loglog(dxs_c, 2 * dxs_c**2, "k:", lw=1, label="$\\mathcal{O}(\\Delta x^2)$")
ax.set(xlabel="$\\Delta x$", ylabel="mean error", title="Order on a smooth solution")
ax.legend(fontsize=7)
plt.show()

# %% [markdown]
# Upwind is first order, as advertised. Lax-Wendroff and the limited schemes are second
# order on smooth data — the limiter costs nothing where the solution is smooth, which is
# the entire design goal. Where it costs something is at smooth *extrema*, which the
# smoothness ratio cannot distinguish from a discontinuity; that is the known weakness of
# TVD schemes and the reason higher-order ENO and WENO schemes were developed.

# %% [markdown]
# ## 7. Failure modes
#
# ### 7a. The non-conservative form gets the shock speed wrong
#
# This is the headline result of the whole notebook. For Burgers' equation the two forms
#
# $$\partial_t u + \partial_x\!\left(\tfrac{1}{2}u^2\right) = 0
# \qquad\text{and}\qquad
# \partial_t u + u\,\partial_x u = 0$$
#
# are algebraically identical wherever $u$ is differentiable. Discretise each with the same
# upwinding and the same mesh, and they disagree the moment a shock forms.

# %%
m = 800
xs = np.linspace(0.0, 1.0, m, endpoint=False)
dxs = xs[1] - xs[0]
dts = 0.4 * dxs
t_end = 0.2
steps_b = int(round(t_end / dts))

u_pulse = ((xs > 0.2) & (xs < 0.4)).astype(float)

fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(xs, u_pulse, "k--", lw=1.2, label="initial")
for cons, colour, label in ((True, "C0", "conservative: $\\partial_t u + \\partial_x(u^2/2) = 0$"),
                            (False, "C3", "non-conservative: $\\partial_t u + u\\partial_x u = 0$")):
    u_b = burgers_fv(u_pulse, dts, dxs, steps_b, conservative=cons)
    ax.plot(xs, u_b, color=colour, lw=1.4, label=label)
ax.axvline(0.4 + 0.5 * t_end, color="grey", ls=":", lw=1.2)
ax.text(0.4 + 0.5 * t_end + 0.01, 0.8, "exact shock\nposition", fontsize=8, color="grey")
ax.set(xlabel="$x$", ylabel="$u$", xlim=(0.1, 0.7),
       title=f"Burgers' equation at $t$ = {t_end}: same physics, two discretisations")
ax.legend(fontsize=8)
plt.show()

print(f"Rankine-Hugoniot shock speed s = (u_L + u_R)/2 = 0.5")
print(f"exact front position at t = {t_end}: 0.4 + 0.5*{t_end} = {0.4 + 0.5 * t_end:.4f}\n")
print(f"{'form':>20}{'mass':>12}{'front x':>12}{'peak':>9}")
print(f"{'exact':>20}{u_pulse.sum() * dxs:>12.5f}{0.4 + 0.5 * t_end:>12.4f}{1.0:>9.3f}")
for cons, label in ((True, "conservative"), (False, "non-conservative")):
    u_b = burgers_fv(u_pulse, dts, dxs, steps_b, conservative=cons)
    front = xs[np.nonzero(u_b > 0.5)[0][-1]]
    print(f"{label:>20}{u_b.sum() * dxs:>12.5f}{front:>12.4f}{u_b.max():>9.3f}")

# %% [markdown]
# The conservative scheme conserves mass to five decimals and puts the shock within one cell
# of the exact position. The non-conservative scheme **loses half the mass** and leaves the
# shock far behind where it belongs.
#
# Both schemes are consistent with their PDE. Both are stable. Both converge. The
# non-conservative one converges to a function that is not a weak solution of the
# conservation law, and refining the mesh converges to the wrong answer faster.
#
# This is why every production hydrodynamics code — including the ALE schemes of `19` — is
# built on fluxes. It is not a stylistic preference.
#
# ### 7b. Godunov's theorem is not negotiable
#
# Lax-Wendroff's oscillations are not a bug to be tuned away. Any linear second-order scheme
# has them.

# %%
fig, ax = plt.subplots()
for nu_val, colour in ((0.1, "C0"), (0.4, "C1"), (0.8, "C3")):
    dt_v = nu_val * dx
    u_lw_v = advect_fv(u0, 1.0, dt_v, dx, int(round(0.5 / dt_v)), limiter="none")
    ax.plot(x, u_lw_v, color=colour, lw=1.2,
            label=f"$\\nu$ = {nu_val}: min {u_lw_v.min():+.3f}, TV {total_variation(u_lw_v):.2f}")
ax.axhline(0.0, color="k", lw=0.7)
ax.set(xlabel="$x$", ylabel="$u$", xlim=(0.5, 1.0), ylim=(-0.35, 1.3),
       title="Lax-Wendroff overshoots at every Courant number")
ax.legend(fontsize=8)
plt.show()

print(f"initial TV = {total_variation(u0):.3f}, initial range [0, 1]\n")
print(f"{'nu':>7}{'TV':>9}{'min':>10}{'max':>9}")
for nu_val in (0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95):
    dt_v = nu_val * dx
    u_lw_v = advect_fv(u0, 1.0, dt_v, dx, int(round(0.5 / dt_v)), limiter="none")
    print(f"{nu_val:>7.2f}{total_variation(u_lw_v):>9.2f}{u_lw_v.min():>10.4f}{u_lw_v.max():>9.4f}")

# %% [markdown]
# Every Courant number overshoots. Reducing $\nu$ does not help — it makes things slightly
# worse, because more steps accumulate more dispersive error. There is no parameter to tune;
# the only escape is a nonlinear scheme.
#
# ### 7c. No limiter is best at everything
#
# Superbee is the sharpest TVD limiter: best at keeping discontinuities crisp, and prone to
# mistaking a gentle gradient for a discontinuity and steepening it. Minmod is the opposite
# extreme. Run both on a smooth pulse and a square one and the trade is explicit.

# %%
u_smooth = np.exp(-120 * (x - 0.4) ** 2)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for name, colour in (("minmod", "C1"), ("vanleer", "C4"), ("superbee", "C2")):
    axes[0].plot(x, advect_fv(u_smooth, 1.0, dt, dx, steps_one_period * 3, limiter=name),
                 color=colour, lw=1.3, label=name)
    axes[1].plot(x, advect_fv(u0, 1.0, dt, dx, steps_one_period * 3, limiter=name),
                 color=colour, lw=1.3, label=name)
axes[0].plot(x, u_smooth, "k--", lw=1, label="exact")
axes[0].set(xlabel="$x$", ylabel="$u$", xlim=(0.25, 0.55), title="Smooth pulse, 3 periods")
axes[1].plot(x, u0, "k--", lw=1, label="exact")
axes[1].set(xlabel="$x$", ylabel="$u$", xlim=(0.15, 0.45), title="Square pulse, 3 periods")
for ax_ in axes:
    ax_.legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"{'limiter':>10}{'smooth: peak':>15}{'smooth: L1 err':>17}{'square: L1 err':>17}")
print(f"{'exact':>10}{u_smooth.max():>15.4f}{0.0:>17.5f}{0.0:>17.5f}")
for name in ("minmod", "vanleer", "mc", "superbee"):
    us = advect_fv(u_smooth, 1.0, dt, dx, steps_one_period * 3, limiter=name)
    uq = advect_fv(u0, 1.0, dt, dx, steps_one_period * 3, limiter=name)
    print(f"{name:>10}{us.max():>15.4f}{np.abs(us - u_smooth).mean():>17.5f}"
          f"{np.abs(uq - u0).mean():>17.5f}")

# %% [markdown]
Read the two error columns together. **Superbee** is by far the best on the square pulse
# — roughly three times better than MC — and it pays about seven times the error of MC on the
# well-resolved smooth pulse, because it treats a gentle gradient as if it were a
# discontinuity and steepens it. **Minmod** is the most diffusive limiter and comes last on
# *both*: it is the safe choice, not the accurate one. **MC** and **van Leer** sit in between
# and are the usual production defaults for exactly that reason.
#
# There is no universally best limiter. The choice encodes an assumption about what your
# solution looks like, and the honest way to make it is to run the comparison above on a
# problem resembling yours.

# %% [markdown]
# ## 8. Cost and comparison
#
# | | Finite differences (`12`) | **Finite volumes** | Finite elements (`14`) |
# |---|---|---|---|
# | Stores | point values | **cell averages** | coefficients of basis functions |
# | Discretises | the differential form | **the integral form** | the weak form |
# | Conservative? | not automatically | **by construction, exactly** | depends on formulation |
# | Shocks | wrong speed unless written in flux form | **correct speed** | needs stabilisation |
# | Unstructured meshes | awkward | **natural** (`17`) | **natural** |
# | Complex geometry | hard | good | **best** |
# | Cost per cell | lowest | low | highest |
#
# Finite volumes cost very little more than finite differences — the flux evaluation is a
# handful of extra operations per face — and buy exact conservation and correct shock speeds.
# For hyperbolic conservation laws there is essentially no reason to use anything else, which
# is why notebooks `16`–`21` are built on this.
#
# What they are not good at is high-order accuracy on smooth problems in complex geometry,
# where reconstructing a high-order polynomial from cell averages across an unstructured mesh
# becomes painful. That is where finite elements (`14`) take over.
#
# **Cost note.** A limiter adds roughly 30% to the cost of a first-order upwind step and
# converts a first-order scheme into a second-order one everywhere the solution is smooth.
# In terms of error per unit work it is one of the best bargains in numerical analysis.

# %% [markdown]
# ## 9. Exercises
#
# 1. Verify the Rankine-Hugoniot condition directly: run the conservative Burgers solver with
#    several $(u_L, u_R)$ pairs, measure the shock speed, and check it equals
#    $(u_L + u_R)/2$. Then try $u_L < u_R$ — you get a rarefaction instead. Does the upwind
#    flux handle it correctly, or does it produce an unphysical expansion shock?
# 2. Implement the Lax-Friedrichs and Richtmyer two-step Lax-Wendroff fluxes and add them to
#    the comparison in §4. Where do they sit on the diffusion/oscillation trade-off?
# 3. Show numerically that minmod is TVD and Lax-Wendroff is not, by tracking $TV$ over 1,000
#    steps for 20 random initial conditions. How would you construct a limiter that *just*
#    violates the Sweby condition, and what does its $TV$ do?
# 4. Extend `advect_fv` to a variable velocity $a(x)$, which is no longer a pure conservation
#    law unless you are careful. Which form — $\partial_t u + \partial_x(au) = 0$ or
#    $\partial_t u + a\partial_x u = 0$ — are you solving, and what physical difference does
#    it make for a compressible flow?
#
# ## 10. References
#
# - Scherer, *Computational Physics*, 3rd ed. — §12.3 (finite volumes, including §12.3.1
#   discretisation of fluxes); ch. 19 (the advection equation): §19.2.2 explicit methods,
#   §19.2.4 finite volume methods, §19.3.2 finite volumes in more dimensions.
# - Kuchařík, *Equation discretization* (`refs/PF2/discr.pdf`) — the finite volume section
#   and "Příklad 2: konečné objemy". Czech version `discr_cz.pdf`.
# - Kuchařík, *Fluid Simulations of Laser-Produced Plasmas* (`refs/PF2/main.pdf`) — why
#   conservative form matters for the Euler equations.
# - Godunov, *A difference scheme for numerical computation of discontinuous solutions*,
#   Mat. Sbornik 47 (1959) 271 — the impossibility theorem of §2.
# - Sweby, *High resolution schemes using flux limiters for hyperbolic conservation laws*,
#   SIAM J. Numer. Anal. 21 (1984) 995 — the TVD region in §3.
# - Reference implementation: `refs/PF2/eul.m` (Kuchařík's Eulerian solver).
# - Implementation: `shared/cfphys/pde/fvm.py`.
