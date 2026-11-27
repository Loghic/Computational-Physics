# %% [markdown]
# # 12 — Finite differences
#
# **What this method is for.** The most direct way to put a PDE on a computer: replace every
# derivative with a difference quotient and solve the resulting algebraic system at the mesh
# nodes. It is the easiest discretisation to derive, the easiest to analyse, and the one
# whose failure modes are best understood — which makes it the right place to learn the
# ideas that `13`–`15` then build on.
#
# The vehicle is the heat equation $\partial_t u = \alpha\,\partial_{xx} u$, chosen because
# it has an exact solution to check against and because it exposes the central trade in all
# of time-dependent PDE work: **explicit schemes are cheap per step but constrained; implicit
# schemes are expensive per step but unconstrained.**
#
# **Read before:** `01_math_toolkit` §2 (difference formulae, order of accuracy), §6 (PDE
# classification), §7 (stability); `03_fields_continuum` §5 (conservation laws).
# **Next:** `13_fvm` fixes what finite differences cannot do — shocks — and `14_fem` takes a
# different route entirely.

# %%
import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp

from cfphys.pde import (amplification, heat_crank_nicolson, heat_explicit, heat_implicit,
                        laplacian_matrix)
from cfphys.util import observed_order, refine, use_style

use_style()

# %% [markdown]
# ## 2. Theory
#
# ### From derivatives to differences
#
# Everything comes from the Taylor expansions of `01_math_toolkit` §1. On a uniform grid
# $x_j = j\,\Delta x$:
#
# $$\left.\frac{\partial u}{\partial x}\right|_j \approx \frac{u_{j+1} - u_{j-1}}{2\Delta x}
# + \mathcal{O}(\Delta x^2), \qquad
# \left.\frac{\partial^2 u}{\partial x^2}\right|_j \approx \frac{u_{j+1} - 2u_j + u_{j-1}}{\Delta x^2}
# + \mathcal{O}(\Delta x^2)$$
#
# The second formula is the **stencil** $(1, -2, 1)/\Delta x^2$ — the single most-used object
# in computational physics. As a matrix it is tridiagonal, which is why so much of this
# subject reduces to solving tridiagonal systems.
#
# ### Three ways to step forward in time
#
# Discretise space the same way in each, and vary only *when* the spatial operator is
# evaluated. With $r = \alpha\,\Delta t/\Delta x^2$:
#
# | Scheme | Update | Accuracy | Stability |
# |---|---|---|---|
# | **FTCS** (explicit) | $u^{n+1}_j = u^n_j + r(u^n_{j+1} - 2u^n_j + u^n_{j-1})$ | $\mathcal{O}(\Delta t) + \mathcal{O}(\Delta x^2)$ | only if $r \le 1/2$ |
# | **BTCS** (implicit) | $u^{n+1}_j - r(u^{n+1}_{j+1} - 2u^{n+1}_j + u^{n+1}_{j-1}) = u^n_j$ | $\mathcal{O}(\Delta t) + \mathcal{O}(\Delta x^2)$ | always |
# | **Crank-Nicolson** | the average of the two | $\mathcal{O}(\Delta t^2) + \mathcal{O}(\Delta x^2)$ | always |
#
# The explicit scheme needs no solve: the new value is written directly in terms of old ones.
# The implicit schemes couple all the new values together, so each step is a linear system.
# For a tridiagonal matrix that costs $\mathcal{O}(n)$, which is the key fact making implicit
# methods practical in 1D.
#
# ### Von Neumann stability analysis
#
# The tool that tells you $r \le 1/2$ without experiment. Substitute a single Fourier mode
# $u^n_j = g^n e^{\mathrm{i}kj\Delta x}$ and ask what $g$ — the **amplification factor** —
# must be. Using $e^{\mathrm{i}k\Delta x} - 2 + e^{-\mathrm{i}k\Delta x} = -4\sin^2(k\Delta x/2)$:
#
# $$g_{\text{FTCS}} = 1 - 4r\sin^2\!\left(\tfrac{k\Delta x}{2}\right), \qquad
# g_{\text{BTCS}} = \frac{1}{1 + 4r\sin^2(\cdot)}, \qquad
# g_{\text{CN}} = \frac{1 - 2r\sin^2(\cdot)}{1 + 2r\sin^2(\cdot)}$$
#
# Stability requires $|g| \le 1$ for **every** mode. The worst case for FTCS is
# $\sin^2 = 1$ (the highest frequency the grid can carry, $k\Delta x = \pi$: a sawtooth
# alternating sign at every node), giving $|1 - 4r| \le 1$, so $r \le 1/2$.
#
# **Why that is so painful.** The condition is $\Delta t \le \Delta x^2/2\alpha$. Halving
# $\Delta x$ to double spatial accuracy forces $\Delta t$ down by **four**, so the total work
# grows by eight. This quadratic penalty is characteristic of parabolic problems and is much
# worse than the linear CFL condition of hyperbolic ones (`01_math_toolkit` §7).

# %% [markdown]
# ## 3. The core algorithm
#
# From `cfphys/pde/fdm.py`. The explicit scheme is one line.

# %%
def heat_explicit_inline(u, alpha, dt, dx, steps):
    """FTCS. No solve — the new value is written straight from the old ones."""
    u = u.copy()
    r = alpha * dt / dx**2
    for _ in range(steps):
        u[1:-1] = u[1:-1] + r * (u[2:] - 2.0 * u[1:-1] + u[:-2])
    return u


def build_implicit_operator(n_interior, r):
    """(I - r dx^2 L) for BTCS — tridiagonal, so the solve is O(n)."""
    return sp.diags([-r, 1.0 + 2.0 * r, -r], [-1, 0, 1],
                    shape=(n_interior, n_interior), format="csc")


n = 201
x = np.linspace(0.0, 1.0, n)
dx = x[1] - x[0]
alpha = 1.0
print(f"grid {n} points, dx = {dx:.4f}")
print(f"explicit stability limit: dt <= dx^2/(2 alpha) = {dx**2 / (2 * alpha):.3e}")

# %% [markdown]
# ## 4. Minimal example, with an exact answer to check against
#
# $u(x, 0) = \sin(\pi x)$ with $u = 0$ at both ends decays without changing shape:
#
# $$u(x, t) = e^{-\pi^2 \alpha t}\sin(\pi x)$$
#
# An eigenfunction of the operator, so any error is purely numerical.

# %%
def exact(x, t, alpha=1.0):
    return np.exp(-np.pi**2 * alpha * t) * np.sin(np.pi * x)


u0 = np.sin(np.pi * x)
t_final = 0.05

rows = []
for name, fn, dt in (("explicit", heat_explicit, 0.4 * dx**2 / alpha),
                     ("implicit", heat_implicit, 0.01),
                     ("crank-nicolson", heat_crank_nicolson, 0.01)):
    steps = int(round(t_final / dt))
    u = fn(u0, alpha, dt, dx, steps)
    err = np.abs(u - exact(x, steps * dt)).max()
    rows.append((name, dt, steps, err))

print(f"{'scheme':>16}{'dt':>12}{'steps':>8}{'max error':>13}")
for name, dt, steps, err in rows:
    print(f"{name:>16}{dt:>12.2e}{steps:>8}{err:>13.3e}")

fig, ax = plt.subplots()
ax.plot(x, u0, "k--", lw=1, label="$t$ = 0")
ax.plot(x, exact(x, t_final), "k", lw=2.5, alpha=0.35, label=f"exact, $t$ = {t_final}")
for (name, _, _, _), (_, fn, dt) in zip(rows, (("", heat_explicit, 0.4 * dx**2 / alpha),
                                               ("", heat_implicit, 0.01),
                                               ("", heat_crank_nicolson, 0.01))):
    ax.plot(x, fn(u0, alpha, dt, dx, int(round(t_final / dt))), lw=1.2, label=name)
ax.set(xlabel="$x$", ylabel="$u$", title="Heat equation: all three agree with the exact decay")
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# Note the step counts. The explicit scheme needed 5,000 steps to reach $t = 0.05$; the
# implicit ones needed 5. That ratio is the whole argument, and it is entirely about
# stability rather than accuracy.

# %% [markdown]
# ## 5. Von Neumann analysis, confirmed
#
# Plot $|g|$ against wavenumber for each scheme. Everything about stability is visible here
# before a single timestep is taken.

# %%
k_dx = np.linspace(0, np.pi, 300)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
for ax, scheme in zip(axes, ("explicit", "implicit", "crank-nicolson")):
    for r_val in (0.1, 0.25, 0.5, 0.8, 2.0):
        g = np.abs(amplification(scheme, r_val, k_dx))
        ax.plot(k_dx / np.pi, g, lw=1.2, label=f"$r$ = {r_val}")
    ax.axhline(1.0, color="crimson", lw=1.2, ls="--")
    ax.set(xlabel="$k\\,\\Delta x / \\pi$", title=scheme, ylim=(0, 2.2))
axes[0].set_ylabel("$|g|$")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.show()

print(f"{'r':>7}{'explicit |g|max':>18}{'implicit':>12}{'Crank-Nicolson':>18}")
for r_val in (0.1, 0.25, 0.5, 0.51, 0.8, 2.0, 100.0):
    gs = [np.abs(amplification(s, r_val, k_dx)).max()
          for s in ("explicit", "implicit", "crank-nicolson")]
    flag = "   <- unstable" if gs[0] > 1 + 1e-12 else ""
    print(f"{r_val:>7.2f}{gs[0]:>18.4f}{gs[1]:>12.4f}{gs[2]:>18.4f}{flag}")

# %% [markdown]
# The explicit curve crosses $|g| = 1$ at exactly $r = 0.5$, and it does so first at
# $k\Delta x = \pi$ — the sawtooth mode. The implicit and Crank-Nicolson factors never
# exceed 1 for any $r$, however large.
#
# But look closer at Crank-Nicolson at $r = 100$: $|g| \to 1$ for the highest modes rather
# than $\to 0$. It is stable, but it barely *damps* high frequencies. The implicit scheme
# crushes them. That difference is invisible on a smooth problem and decisive on a rough
# one — §7 makes it bite.

# %% [markdown]
# ## 6. Convergence: measuring both orders
#
# Two separate refinements. Refining $\Delta x$ with $\Delta t$ tiny isolates the spatial
# order; refining $\Delta t$ with $\Delta x$ fine isolates the temporal order.

# %%
def spatial_error(n_points, scheme_fn, dt_small=2e-6):
    xs = np.linspace(0.0, 1.0, n_points)
    dxs = xs[1] - xs[0]
    steps = int(round(0.02 / dt_small))
    u = scheme_fn(np.sin(np.pi * xs), alpha, dt_small, dxs, steps)
    return np.abs(u - exact(xs, steps * dt_small)).max()


def temporal_error(dt, scheme_fn, n_points=401):
    """Error against a reference on the SAME grid with a tiny timestep.

    Comparing against the exact solution would mix in the spatial error, which at these
    grids is larger than the temporal error being measured — and the fit would then report
    the wrong order.
    """
    xs = np.linspace(0.0, 1.0, n_points)
    dxs = xs[1] - xs[0]
    u0_t = np.sin(np.pi * xs)
    reference = scheme_fn(u0_t, alpha, 1e-5, dxs, int(round(0.02 / 1e-5)))
    u = scheme_fn(u0_t, alpha, dt, dxs, int(round(0.02 / dt)))
    return np.abs(u - reference).max()


grids = np.array([21, 41, 81, 161, 321])
dxs = 1.0 / (grids - 1)
err_space = np.array([spatial_error(int(g), heat_crank_nicolson) for g in grids])

dts = np.array([4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4])
err_cn = np.array([temporal_error(d, heat_crank_nicolson) for d in dts])
err_bt = np.array([temporal_error(d, heat_implicit) for d in dts])

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].loglog(dxs, err_space, "o-", label="measured")
axes[0].loglog(dxs, err_space[0] * (dxs / dxs[0]) ** 2, "k--", lw=1, label="$\\mathcal{O}(\\Delta x^2)$")
axes[0].set(xlabel="$\\Delta x$", ylabel="max error", title="Spatial order")
axes[0].legend(fontsize=8)

axes[1].loglog(dts, err_bt, "s-", label="implicit (BTCS)")
axes[1].loglog(dts, err_cn, "o-", label="Crank-Nicolson")
axes[1].loglog(dts, err_bt[0] * (dts / dts[0]), "k--", lw=1, label="$\\mathcal{O}(\\Delta t)$")
axes[1].loglog(dts, err_cn[0] * (dts / dts[0]) ** 2, "k:", lw=1, label="$\\mathcal{O}(\\Delta t^2)$")
axes[1].set(xlabel="$\\Delta t$", ylabel="max error", title="Temporal order")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"spatial order, Crank-Nicolson : {observed_order(dxs, err_space):.3f}   (expect 2)")
print(f"temporal order, implicit      : {observed_order(dts, err_bt):.3f}   (expect 1)")
print(f"temporal order, Crank-Nicolson: {observed_order(dts, err_cn):.3f}   (expect 2)")

# %% [markdown]
# Exactly the advertised orders. This is the measurement from `01_math_toolkit` §2 applied
# to a PDE, and it is the standard way to verify a solver: if the derivation promised second
# order and you measure first, the implementation is wrong — usually at a boundary.

# %% [markdown]
# ## 7. Failure modes
#
# ### 7a. Crossing the explicit stability limit
#
# The sawtooth mode grows by $|1 - 4r|$ per step. At $r = 0.52$ that is 1.08 — eight percent
# per step, compounded.

# %%
u_start = np.where(np.abs(x - 0.5) < 0.1, 1.0, 0.0)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for r_val, style in ((0.4, "-"), (0.5, "-"), (0.52, "--")):
    dt_r = r_val * dx**2 / alpha
    u = heat_explicit(u_start, alpha, dt_r, dx, 200)
    label = f"$r$ = {r_val}" + ("  (unstable)" if r_val > 0.5 else "")
    axes[0].plot(x, np.clip(u, -2, 2), style, lw=1.2, label=f"{label}, peak {np.abs(u).max():.1e}")
axes[0].set(xlabel="$x$", ylabel="$u$", ylim=(-1.5, 1.8), title="200 steps of FTCS")
axes[0].legend(fontsize=7)

for r_val in (0.45, 0.50, 0.52, 0.55):
    dt_r = r_val * dx**2 / alpha
    peaks = [np.abs(heat_explicit(u_start, alpha, dt_r, dx, s)).max() for s in range(0, 260, 20)]
    axes[1].semilogy(range(0, 260, 20), peaks, "o-", ms=3, label=f"$r$ = {r_val}")
axes[1].set(xlabel="steps", ylabel="peak $|u|$", title="Growth is geometric")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

for r_val in (0.45, 0.50, 0.52, 0.55):
    g_max = np.abs(amplification("explicit", r_val, np.pi))
    dt_r = r_val * dx**2 / alpha
    peak = np.abs(heat_explicit(u_start, alpha, dt_r, dx, 250)).max()
    print(f"r = {r_val:.2f}:  |g| at k dx = pi is {g_max:.3f},  peak after 250 steps {peak:.3e}")

# %% [markdown]
# At $r = 0.52$, $|g| = 1.08$ and $1.08^{250} \approx 2\times10^{8}$ — which is what the
# measurement shows. Von Neumann analysis predicted the growth rate quantitatively, before
# running anything.
#
# ### 7b. Crank-Nicolson ringing on a discontinuity
#
# Unconditional stability is not unconditional *usefulness*. With $|g| \to -1$ for the
# highest modes at large $r$, Crank-Nicolson keeps high-frequency content alive and flips its
# sign every step. A smooth initial condition has none; a step function is made of it.

# %%
u_step = (np.abs(x - 0.5) < 0.012).astype(float)    # a narrow spike: all the high modes
dt_big = 50.0 * dx**2                                # r = 50

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for steps_n, ax in ((1, axes[0]), (5, axes[1])):
    ax.plot(x, u_step, "k--", lw=1, label="initial")
    ax.plot(x, heat_crank_nicolson(u_step, alpha, dt_big, dx, steps_n), lw=1.3,
            label="Crank-Nicolson")
    ax.plot(x, heat_implicit(u_step, alpha, dt_big, dx, steps_n), lw=1.3, label="implicit")
    ax.set(xlabel="$x$", ylabel="$u$", xlim=(0.35, 0.65),
           title=f"{steps_n} step(s), $r$ = {alpha * dt_big / dx**2:.0f}")
    ax.axhline(0.0, color="k", lw=0.6)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"r = {alpha * dt_big / dx**2:.0f}, initial data in [0, 1]:\n")
print(f"{'steps':>7}{'Crank-Nicolson min':>22}{'implicit min':>16}")
for steps_n in (1, 2, 5, 10):
    cn_n = heat_crank_nicolson(u_step, alpha, dt_big, dx, steps_n)
    bt_n = heat_implicit(u_step, alpha, dt_big, dx, steps_n)
    print(f"{steps_n:>7}{cn_n.min():>22.4f}{bt_n.min():>16.4f}")
print(f"\n|g| at k dx = pi:  CN {abs(amplification('crank-nicolson', alpha * dt_big / dx**2, np.pi)):.4f}"
      f",  implicit {abs(amplification('implicit', alpha * dt_big / dx**2, np.pi)):.2e}")

# %% [markdown]
# Crank-Nicolson produces values well below zero — a negative temperature, from an equation
# whose exact solution obeys a maximum principle and can never leave $[0, 1]$. The implicit
# scheme, nominally *less* accurate in time, stays non-negative throughout, because it
# annihilates the high modes rather than preserving them with a flipped sign.
#
# Note that a step function would not have shown this: its Dirichlet ends pin the solution
# between them. It takes a narrow spike — something with real content at
# $k\Delta x \approx \pi$ — to excite the mode that misbehaves. Choosing a test problem
# that can actually fail is part of testing.
#
# This is a recurring theme: **higher formal order does not mean better behaviour near
# discontinuities**. Notebook `13` meets it again as spurious oscillations in advection, and
# the fix there — flux limiters — is of the same character as the fix here, which is to use
# a more dissipative scheme where the solution is rough.
#
# ### 7c. A boundary condition that quietly destroys the order
#
# Interior accuracy is easy. Nearly every lost convergence order in practice comes from the
# boundary. Here a Neumann condition $\partial_x u = 0$ is applied two ways: a one-sided
# first-order difference, and a second-order ghost-node reflection.

# %%
def heat_neumann(u, alpha_, dt, dx_, steps, order):
    """Insulated at x = 0, Dirichlet at x = 1."""
    u = u.copy()
    r = alpha_ * dt / dx_**2
    for _ in range(steps):
        new = u.copy()
        new[1:-1] = u[1:-1] + r * (u[2:] - 2.0 * u[1:-1] + u[:-2])
        if order == 1:
            new[0] = new[1]                                  # u_0 = u_1: first order
        else:
            new[0] = u[0] + 2.0 * r * (u[1] - u[0])          # ghost node u_-1 = u_1
        u = new
    return u


def neumann_exact(xs, t):
    """cos(pi x / 2) is an eigenfunction with u'(0) = 0 and u(1) = 0."""
    return np.exp(-(np.pi / 2) ** 2 * t) * np.cos(np.pi * xs / 2)


errs = {1: [], 2: []}
grids_n = np.array([21, 41, 81, 161, 321])
for g in grids_n:
    xs = np.linspace(0.0, 1.0, int(g))
    dxs = xs[1] - xs[0]
    dt_n = 0.4 * dxs**2
    steps_n = int(round(0.05 / dt_n))
    for order in (1, 2):
        u = heat_neumann(neumann_exact(xs, 0.0), 1.0, dt_n, dxs, steps_n, order)
        errs[order].append(np.abs(u - neumann_exact(xs, steps_n * dt_n)).max())

dxs_n = 1.0 / (grids_n - 1)
fig, ax = plt.subplots()
for order, style in ((1, "o-"), (2, "s-")):
    ax.loglog(dxs_n, errs[order], style, label=f"order-{order} boundary")
ax.loglog(dxs_n, errs[2][0] * (dxs_n / dxs_n[0]) ** 2, "k--", lw=1, label="$\\mathcal{O}(\\Delta x^2)$")
ax.set(xlabel="$\\Delta x$", ylabel="max error", title="The boundary sets the global order")
ax.legend(fontsize=8)
plt.show()

for order in (1, 2):
    print(f"order-{order} boundary -> measured global order "
          f"{observed_order(dxs_n, np.array(errs[order])):.3f}")

# %% [markdown]
# The interior stencil is second order in both runs. The first-order boundary drags the
# *global* order down to one — a single row of the matrix destroying the accuracy of all the
# others. Whenever a solver measures a lower order than its derivation promises, the boundary
# is the first place to look.

# %% [markdown]
# ## 8. Cost and comparison
#
# | | Explicit (FTCS) | Implicit (BTCS) | Crank-Nicolson |
# |---|---|---|---|
# | Work per step | $\mathcal{O}(n)$, no solve | $\mathcal{O}(n)$ tridiagonal solve | same as BTCS |
# | Timestep limit | $\Delta t \le \Delta x^2/2\alpha$ | none | none |
# | Order in time | 1 | 1 | 2 |
# | High-frequency damping | strong | strong | **weak** |
# | Monotone (no overshoot)? | yes, if $r \le 1/2$ | yes | **no** |
# | Parallelises | trivially | needs a parallel solver | needs a parallel solver |
#
# **When explicit still wins.** In 1D the tridiagonal solve is so cheap that implicit nearly
# always wins. In 3D the matrix is no longer tridiagonal, a direct solve is out of the
# question, and you need multigrid or conjugate gradients (Scherer §5.6) — enough extra
# machinery that explicit schemes stay competitive, especially on GPUs where the triviality
# of the update matters more than the step count.
#
# **The structural point.** Finite differences discretise the *differential* form of the
# equation, which presumes the solution is differentiable. For the heat equation it is —
# diffusion smooths everything, instantly. For hyperbolic problems it is not: shocks form
# from smooth data in finite time (`03_fields_continuum` §7), and a finite difference scheme
# applied blindly converges to a shock moving at the **wrong speed**. That is not a stability
# problem and no amount of refinement fixes it. It is why notebook `13` discretises the
# integral form instead.

# %% [markdown]
# ## 9. Exercises
#
# 1. Derive the von Neumann factor for the fully explicit scheme applied to the *advection*
#    equation with centred space differences, and show $|g| > 1$ for every $r$ — FTCS is
#    unconditionally **unstable** for advection. Why does the same spatial stencil behave so
#    differently on the two equations?
# 2. Implement the Du Fort-Frankel scheme and verify it is unconditionally stable but only
#    *conditionally consistent*: it converges to the heat equation only if
#    $\Delta t/\Delta x \to 0$. What does it converge to otherwise?
# 3. Extend the explicit solver to 2D and confirm the stability limit becomes
#    $r_x + r_y \le 1/2$. Then implement alternating-direction implicit (ADI) and show it is
#    unconditionally stable while only ever solving tridiagonal systems.
# 4. Solve the heat equation with a temperature-dependent $\alpha(u)$ (physically, a
#    conductivity that rises with temperature, as in notebook `21`). The implicit scheme now
#    gives a *nonlinear* system — implement a Newton iteration and compare its cost against
#    simply using small explicit steps.
#
# ## 10. References
#
# - Scherer, *Computational Physics*, 3rd ed. — §12.2 (finite differences): §12.2.1
#   differences in time, §12.2.2 stability analysis, §12.2.3 the method of lines,
#   §12.2.4 eigenvector expansion. Ch. 21 (diffusion) covers §21.2.1 explicit Euler,
#   §21.2.2 implicit Euler, §21.2.3 Crank-Nicolson and §21.2.4 error order analysis directly.
# - Kuchařík, *Equation discretization* (`refs/PF2/discr.pdf`) — the finite difference
#   section, stencils, and the stability table. Czech version `discr_cz.pdf`.
# - Stickler & Schachinger, *Basic Concepts in Computational Physics*, 2nd ed. — the PDE
#   chapters.
# - Implementation: `shared/cfphys/pde/fdm.py`.
