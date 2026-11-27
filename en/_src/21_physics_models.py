# %% [markdown]
# # 21 — Physics models: equation of state, heat conduction, laser absorption
#
# **What this is for.** The Euler equations of notebook `16` are three conservation laws in
# four unknowns, with no dissipation and no energy source. Notebooks `17`–`20` built the
# numerical machinery to solve them on a moving, multi-material mesh — and solved nothing
# physical, because an ideal gas with no conduction and no heating does not describe a
# laser-irradiated target.
#
# Three closures turn that machinery into a simulation:
#
# $$\frac{\mathrm{d}\rho}{\mathrm{d}t} = -\rho\,\nabla\!\cdot\mathbf{w},\qquad
# \rho\frac{\mathrm{d}\mathbf{w}}{\mathrm{d}t} = -\nabla p,\qquad
# \rho\frac{\mathrm{d}\varepsilon}{\mathrm{d}t} = -p\,\nabla\!\cdot\mathbf{w}
# + \underbrace{\nabla\!\cdot(\kappa\nabla T)}_{\text{conduction}}
# - \underbrace{\nabla\!\cdot\mathbf{I}}_{\text{laser}}$$
#
# with $p = P(\rho,\varepsilon)$ the **equation of state** closing the system. All three are
# where the physics actually lives, and all three change the numerics: the EOS decides the
# sound speed and therefore the timestep, the conduction term is parabolic and makes the
# problem implicit, and the laser term is a source that can destroy a cell in one step.
#
# This notebook is about those models and their numerical consequences. It is deliberately
# more about *why each one is hard to discretise* than about plasma physics — the physics is
# in Kuchařík's slides and the papers in §10.
#
# **Read before:** `16_euler_equations` §2 (what the EOS closes), `12_fdm` §2–§6 (implicit
# schemes, von Neumann stability, which is why §5 exists), `02_mechanics_statphys` §6
# (temperature, equipartition, degrees of freedom).
# **Next:** this closes Part 4. `22_neural_networks` opens the data-driven part.

# %%
import numpy as np
import matplotlib.pyplot as plt
import scipy.constants as sc

from cfphys.hydro import (FACE_AVERAGES, conduction_solve, conduction_step,
                          critical_density, deposit_bremsstrahlung, deposit_critical,
                          eos_ideal, eos_stiffened, free_streaming_limit, front_position,
                          inverse_bremsstrahlung, limit_conductivity, sound_speed_ideal,
                          sound_speed_stiffened, spitzer_harm)
from cfphys.util import use_style

use_style()

# %% [markdown]
# ## 2. Theory
#
# ### Equation of state
#
# The ideal gas, $p = (\gamma-1)\rho\varepsilon$, is right for a hot dilute corona and
# wrong for everything else. Its fatal property for a condensed material: at
# $\varepsilon \to 0$ it gives $p \to 0$ and $c_s \to 0$, however compressed the material
# is. A solid at room temperature would have no pressure and no sound speed, so a shock
# could not propagate into it.
#
# The **stiffened gas** adds one constant standing in for the cohesive forces an ideal gas
# does not have:
#
# $$p = (\gamma-1)\rho\varepsilon - \gamma\, p_\infty,
# \qquad c_s^2 = \frac{\gamma\,(p + p_\infty)}{\rho}$$
#
# Two parameters, and it captures the essential behaviour of a liquid or a soft solid. Note
# it also has a validity floor: below $\rho\varepsilon = p_\infty$ the sound speed is
# imaginary, meaning the state is in tension and the model has left its range.
#
# Real laser-plasma work needs much more. The slides name the actual options:
#
# - **QEOS** — theoretical: Thomas-Fermi for the electrons, the Cowan model for the ions.
# - **SESAME** — tables of measured values plus interpolation, from LANL.
# - **FEOS**, **Badger** — modifications of those.
# - **HerEOS** — a library for Hermite interpolation of tabulated data.
#
# A tabulated EOS costs a table lookup and an interpolation *per cell per step*, which can
# dominate the runtime, and its derivatives must be continuous or the sound speed becomes
# noisy — hence the care over the interpolation scheme.
#
# ### Heat conduction
#
# A parabolic term in the energy equation, usually handled by operator splitting:
# advance the hydrodynamics, then solve
#
# $$\rho\,\frac{\partial \varepsilon}{\partial t} = \nabla\!\cdot(\kappa\nabla T)
# \quad\Longrightarrow\quad
# \frac{\partial T}{\partial t} = \frac{1}{\rho\,\varepsilon_T}\nabla\!\cdot(\kappa\nabla T)$$
#
# where $\varepsilon_T = \partial\varepsilon/\partial T$ is computed numerically from the
# EOS. In a staggered ALE code this is solved by the **support operators** method, which
# builds discrete gradient and divergence operators that satisfy the Green-Gauss identities
# on a distorted mesh — the finite difference stencils of `12` are not available there.
#
# The coefficient is the classical **Spitzer-Härm** electron conductivity:
#
# $$\kappa = 20\left(\frac{2}{\pi}\right)^{3/2}
# \frac{k^{7/2}}{\sqrt{m_e}\,e^4}\,\frac{T^{5/2}}{Z\ln\Lambda}\,\delta_{ee},
# \qquad \delta_{ee} = 0.095\,\frac{Z + 0.24}{1 + 0.24\,Z}$$
#
# **That expression is in Gaussian units.** In SI it needs a factor $(4\pi\varepsilon_0)^2$,
# because in Gaussian units $e^2$ has dimensions of energy × length and no $\varepsilon_0$
# appears anywhere. §4 measures what omitting it costs: a factor of $8\times10^{19}$. This
# is the single most common way to get plasma transport coefficients wrong, and nothing in
# the code will complain.
#
# The $T^{5/2}$ is the numerically important part. A factor of two in temperature is a
# factor $2^{5/2} = 5.66$ in conductivity, so the equation is strongly nonlinear and the
# explicit stability limit $\Delta t < \rho c_V \Delta x^2 / (2\kappa)$ collapses precisely
# where the physics is interesting. §5 quantifies the collapse.
#
# ### Flux limiting
#
# Spitzer-Härm is a *diffusive* approximation and assumes a mean free path short compared
# with the temperature scale length. At a laser-driven gradient that assumption fails and
# the formula returns a heat flux larger than free electrons could physically carry. The
# cure is to cap it at the free-streaming flux
#
# $$q_{\text{max}} = f\, n_e\, k\, T\, v_{\text{th}},
# \qquad v_{\text{th}} = \sqrt{kT/m_e}$$
#
# and renormalise $\tilde\kappa = c\,\kappa$ with $c = \min(1, q_{\text{max}}/|q|)$. The
# coefficient $f$ is between 0.05 and 0.3 in practice — an admitted fudge factor standing in
# for kinetic physics the fluid model does not contain. Because $\tilde\kappa$ depends on
# the solution, the conduction system has to be solved **twice** per step: once to get the
# flux, once with the renormalised coefficient.
#
# ### Laser absorption
#
# Light cannot propagate where the plasma frequency exceeds the laser frequency. The
# **critical density** is where they are equal:
#
# $$n_c = \frac{\varepsilon_0 m_e \omega^2}{e^2},
# \qquad \rho_c = n_c\,\frac{\mu\, m_u}{Z}$$
#
# The simplest model deposits the whole beam at the critical surface. It is cheap, needs one
# free coefficient $C_A$, and has a well-known pathology that Kuchařík's slides name
# directly: the entire beam lands in **one cell**, that cell's internal energy jumps, its
# sound speed jumps, the CFL timestep collapses, and the result is a "series of cell
# explosions". §7 measures the spike.
#
# Better models:
#
# - **Inverse bremsstrahlung**, where the beam is absorbed gradually along its path with a
#   coefficient $\propto (\rho/\rho_c)^2 / (T^{3/2}\sqrt{1 - \rho/\rho_c})$ — most of the
#   energy lands in a layer just below critical rather than in one cell.
# - **Ray tracing** — follow each ray through the mesh including refraction; geometrical
#   optics.
# - **Wave-based** — a stationary solution of Maxwell's equations, with the `15` machinery.
#
# ### And what is still missing after all that
#
# The slides list the models a serious code also needs: a **two-temperature** model
# (separate $T_e$ and $T_i$, two energy equations and an exchange term), a **phase
# transition** model with the latent heats of melting and evaporation, and **non-local**
# energy transport for radiative transfer over distances longer than a cell.

# %% [markdown]
# ## 3. The core algorithms
#
# **Implicit nonlinear conduction**, Picard-linearised. Freeze $\kappa$, solve the linear
# tridiagonal system, recompute $\kappa$, repeat:
#
# ```python
# for _ in range(picard):
#     k  = kappa_fn(T_new)
#     kf = FACE_AVERAGES[face](k[:-1], k[1:])     # cell values -> face values
#     lam = dt / (rho_cv * dx**2)
#     # tridiagonal: -lam kf | 1 + lam (kf_l + kf_r) | -lam kf
#     T_new = spsolve(A, T)
#     if converged: break
# ```
#
# The one line that looks like a detail and is not: `FACE_AVERAGES[face]`. §7 measures it.
#
# **Laser deposition**, marching the beam inward:
#
# ```python
# for i in range(len(rho)):
#     if rho[i] >= rho_crit:
#         power[i] += I / dx        # whatever is left lands at the critical surface
#         break
#     absorbed = I * (1.0 - np.exp(-k[i] * dx))
#     power[i] = absorbed / dx
#     I -= absorbed
# ```

# %% [markdown]
# ## 4. Equation of state: what one extra constant buys
#
# Water at its ambient state, $\rho = 1000\ \mathrm{kg/m^3}$ and $p = 1$ bar. The stiffened
# gas needs $\varepsilon = (p + \gamma p_\infty)/((\gamma-1)\rho)$ to sit there, which is a
# large reference internal energy — that is the whole point of the model.

# %%
GAMMA_W, P_INF, RHO_W = 4.4, 6.0e8, 1000.0
e_amb = (1e5 + GAMMA_W * P_INF) / ((GAMMA_W - 1.0) * RHO_W)

print(f"water, rho = {RHO_W:.0f} kg/m^3, p = 1 bar  =>  stiffened eps = {e_amb:.5e} J/kg")
print(f"  stiffened:  p = {eos_stiffened(RHO_W, e_amb, GAMMA_W, P_INF):.4e} Pa, "
      f"c = {sound_speed_stiffened(RHO_W, eos_stiffened(RHO_W, e_amb, GAMMA_W, P_INF), GAMMA_W, P_INF):.1f} m/s")
print(f"  ideal gas at the same rho and p:      c = {sound_speed_ideal(RHO_W, 1e5, 1.4):.1f} m/s")
print(f"  ideal gas fed water's actual eps:     p = {eos_ideal(RHO_W, e_amb, 1.4):.4e} Pa "
      f"(= {eos_ideal(RHO_W, e_amb, 1.4) / 1e5:.0f} bar)")
print(f"  measured, water at 20 C:              c = 1482 m/s")
print()
print("compress by 1% at constant internal energy:")
for name, p0, p1 in (("ideal", eos_ideal(RHO_W, e_amb, 1.4), eos_ideal(RHO_W * 1.01, e_amb, 1.4)),
                     ("stiffened", eos_stiffened(RHO_W, e_amb, GAMMA_W, P_INF),
                      eos_stiffened(RHO_W * 1.01, e_amb, GAMMA_W, P_INF))):
    print(f"  {name:10s} p: {p0:+.4e} -> {p1:+.4e} Pa    delta p = {p1 - p0:+.3e}")

# %% [markdown]
# Three separate failures of the ideal gas law on the same state:
#
# - At water's actual density and pressure it gives a sound speed of **11.8 m/s** against the
#   measured 1482 — a factor of **125** low. The stiffened gas gives 1625, about 10% high.
# - Fed water's actual internal energy it predicts **3,106 bar** for water sitting in a glass.
# - Under 1% compression it stiffens by $3.1\times10^{6}$ Pa; the stiffened gas by
#   $2.6\times10^{7}$, **8.5 times** more. Compressibility is the property that matters for
#   shock propagation, and the ideal gas gets it badly wrong for a liquid.
#
# One extra constant fixes the order of magnitude. It does not fix the 10% — that needs a
# tabulated EOS, and the cost is a table lookup per cell per step.
#
# ## 5. Heat conduction: the $T^{5/2}$ problem
#
# First, the coefficient — and the unit trap of §2.

# %%
print("Spitzer-Harm, Z = 1, ln(Lambda) = 10, cross-checked against the practical form")
print("   kappa ~ 1.8e-10 T^(5/2) / (Z lnL)  W/(m K),  T in kelvin")
print(f"{'T [K]':>11s} {'slide formula (SI)':>20s} {'practical form':>16s} {'ratio':>8s}")
for T_k in (1e4, 1e5, 1e6, 1.16e7):
    k_sh = spitzer_harm(T_k)
    k_eng = 1.8e-10 * T_k ** 2.5 / 10.0
    print(f"{T_k:11.3e} {k_sh:20.4e} {k_eng:16.4e} {k_sh / k_eng:8.4f}")
print()
print(f"  the omitted (4 pi eps0)^2 would scale kappa by "
      f"{1.0 / (4 * np.pi * sc.epsilon_0) ** 2:.3e}")
print(f"  kappa(2T) / kappa(T) = {spitzer_harm(2e6) / spitzer_harm(1e6):.4f}   "
      f"(2^(5/2) = {2 ** 2.5:.4f})")

# %% [markdown]
# A ratio of **1.0321, constant across three decades of temperature** — so the Gaussian
# formula from the slides, converted to SI with $(4\pi\varepsilon_0)^2$, reproduces the
# standard engineering coefficient to 3%. That is a genuine independent check: the exponent
# and the prefactor both agree, and the residual 3% is the level at which the two published
# forms differ in their treatment of $\delta_{ee}$.
#
# Omitting the factor would have scaled every conductivity by $8\times10^{19}$, and the only
# symptom would have been a timestep that collapsed for no apparent reason.
#
# ### Why the solve has to be implicit

# %%
nx_demo, dx_demo = 200, 1.0 / 200
print(f"explicit stability limit dt < dx^2 / (2 kappa), for kappa = T^(5/2), dx = {dx_demo}")
print(f"{'T':>8s} {'kappa':>12s} {'dt_max':>12s} {'steps to t = 0.01':>20s}")
for T0 in (1.0, 10.0, 100.0):
    k = T0 ** 2.5
    dt_max = dx_demo ** 2 / (2 * k)
    print(f"{T0:8.1f} {k:12.3e} {dt_max:12.3e} {int(0.01 / dt_max) + 1:20d}")

# %% [markdown]
# A tenfold rise in temperature costs a factor of 316 in timestep. At $T = 100$ the explicit
# scheme needs **80 million steps** to reach $t = 0.01$ on a 200-cell mesh. The implicit
# solve below covers a comparable interval in tens of steps, at the cost of a tridiagonal
# solve per Picard iteration.
#
# ### Verifying the implicit solver
#
# Against the exact solution of the *linear* problem, $\kappa = 1$, which is a spreading
# Gaussian. The domain is wide enough that the Dirichlet ends never see the pulse — a
# mismatch there would otherwise set an error floor and hide the real convergence.

# %%
L_WIDE = 2.0
analytic = lambda x, t: np.exp(-(x - 1.0) ** 2 / (4 * t)) / np.sqrt(4 * np.pi * t)
unit_kappa = lambda T: np.ones_like(T)

print(f"analytic T at the boundary x = 0, t = 0.01: {analytic(np.array([0.0]), 0.01)[0]:.2e}")
for label, power in (("dt ~ dx^2  (both errors shrink)", 2),
                     ("dt fixed   (the time error dominates)", 0)):
    print(f"\n{label}")
    prev = None
    for nx in (100, 200, 400, 800):
        dx = L_WIDE / nx
        x = (np.arange(nx) + 0.5) * dx
        steps = int(50 * (nx / 100) ** power)
        T = conduction_solve(analytic(x, 0.002), unit_kappa, dx, (0.01 - 0.002) / steps,
                             steps, bc="dirichlet")
        err = float(np.max(np.abs(T - analytic(x, 0.01))))
        print(f"  nx = {nx:4d}, {steps:5d} steps:  Linf = {err:.4e}"
              + ("" if prev is None else f"   order = {np.log2(prev / err):.3f}"))
        prev = err

# %% [markdown]
# **Order 2.000** when the timestep is refined with the mesh: second order in space, as the
# three-point stencil should be. Hold the timestep fixed and the order collapses to 0.03 —
# backward Euler is only first order in time, and past 200 cells that term is all there is.
#
# This is worth internalising as a verification habit: an order study that refines only the
# mesh measures whichever error is largest, not the one you meant to measure.

# %% [markdown]
# ## 6. Behaviour: the nonlinear heat wave
#
# With $\kappa \propto T^n$ the diffusion equation develops something linear diffusion never
# does — a **sharp front**, with the solution exactly zero beyond it. There are two
# self-similar solutions with different exponents, and they test different things.

# %%
NX_W, L_W = 600, 1.0
dx_w = L_W / NX_W
x_w = (np.arange(NX_W) + 0.5) * dx_w


def heat_wave(n_exp, bc, hot_cells, steps, dt=2e-5, face="arithmetic", floor=1e-6):
    """Run kappa = T^n conduction and track the front position over time."""
    kappa_fn = lambda T: np.maximum(T, 1e-12) ** n_exp
    T = np.full(NX_W, floor)
    T[:hot_cells] = 1.0
    times, fronts = [], []
    for k in range(1, steps + 1):
        T = conduction_step(T, kappa_fn, dx_w, dt, bc=bc, face=face)
        if bc == "dirichlet":
            T[0] = 1.0
        if k % (steps // 12) == 0:
            times.append(k * dt)
            fronts.append(front_position(x_w, T, 10 * floor))
    return np.array(times), np.array(fronts), T


print("(a) fixed surface temperature:  theory  x_f ~ t^(1/2),  for ANY n")
for n_exp in (0.0, 2.5, 5.0):
    ts, ps, _ = heat_wave(n_exp, "dirichlet", 1, 600)
    half = len(ts) // 2
    slope = np.polyfit(np.log(ts[half:]), np.log(ps[half:]), 1)[0]
    print(f"   n = {n_exp:4.1f}:  measured exponent {slope:.4f}   "
          f"front {ps[0]:.4f} -> {ps[-1]:.4f}")

print("\n(b) instantaneous point source, insulated:  theory  x_f ~ t^(1/(n+2))")
for n_exp in (0.0, 1.0, 2.5, 5.0):
    ts, ps, _ = heat_wave(n_exp, "insulated", 6, 2000)
    half = len(ts) // 2
    if np.all(np.isfinite(ps[half:])):
        slope = np.polyfit(np.log(ts[half:]), np.log(ps[half:]), 1)[0]
        print(f"   n = {n_exp:4.1f}:  measured {slope:.4f}   theory {1 / (n_exp + 2):.4f}   "
              f"front {ps[0]:.4f} -> {ps[-1]:.4f}")
    else:
        print(f"   n = {n_exp:4.1f}:  no front exists - see below")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for n_exp, colour in ((0.0, "C0"), (1.0, "C1"), (2.5, "C2"), (5.0, "C3")):
    _, _, T = heat_wave(n_exp, "dirichlet", 1, 600)
    axes[0].plot(x_w, T, colour, lw=1.3, label=f"$n$ = {n_exp}")
    ts, ps, _ = heat_wave(n_exp, "insulated", 6, 2000)
    if np.all(np.isfinite(ps)):
        axes[1].loglog(ts, ps, colour + "o-", ms=3, lw=1,
                       label=f"$n$ = {n_exp}, slope {np.polyfit(np.log(ts), np.log(ps), 1)[0]:.3f}")
axes[0].set(xlabel="x", ylabel="T", xlim=(0, 0.4), yscale="log", ylim=(1e-7, 2),
            title=r"fixed surface $T$: larger $n$ $\Rightarrow$ sharper front")
axes[1].set(xlabel="t", ylabel="front position",
            title="point source: the exponent reveals $n$")
for ax in axes:
    ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# **(a) Fixed surface temperature gives exponent $1/2$ regardless of $n$** — measured 0.495,
# 0.483, 0.485 for $n = 0, 2.5, 5$. With $T$ pinned at the boundary the problem has no scale
# other than $x/\sqrt{t}$, so the nonlinearity changes the front's *shape* and its *speed*
# but not its scaling. A test that only measures this exponent cannot tell $n = 0$ from
# $n = 5$.
#
# **(b) The point source gives $1/(n+2)$**, which does depend on $n$ — measured 0.3258
# against 0.3333 for $n = 1$, and **0.2236 against 0.2222** for $n = 2.5$, the Spitzer
# exponent. That is a 0.6% agreement with a nontrivial analytic result, and it validates the
# nonlinear solve properly. ($n = 5$ measures 0.124 against 0.143 because its front has
# barely moved and is still inside the initial transient.)
#
# **And $n = 0$ has no front at all.** Linear diffusion gives a Gaussian with infinite
# support, so `front_position` finds nothing and returns `nan`. That is not a numerical
# failure — it is the qualitative difference the nonlinearity introduces, and it is why
# laser-driven heat waves have a visible edge.

# %% [markdown]
# ## 7. Failure modes
#
# ### 7a. The face average, which looks like a detail and stops the physics
#
# The conduction solve has cell-centred $\kappa$ and needs face values. Three plausible
# averages, one of which is textbook-correct and wrong here.

# %%
print("nonlinear front, n = 2.5, fixed surface temperature, t = 0.012")
print(f"{'face average':>14s} {'front position':>16s} {'cells advanced':>16s}")
for face in FACE_AVERAGES:
    ts, ps, _ = heat_wave(2.5, "dirichlet", 1, 600, face=face)
    print(f"{face:>14s} {ps[-1]:16.4f} {ps[-1] / dx_w:16.1f}")

# %% [markdown]
# The **harmonic mean stops the front dead** — 0.0025, one and a half cells, which is to say
# it has not moved. Arithmetic and upwind advance it to 0.109 and 0.114, forty-odd times
# further.
#
# The harmonic mean is the *correct* average for resistances in series, and for a
# piecewise-constant conductivity it is the right answer. But it is dominated by the
# **smaller** of the two values, and across a nonlinear front $\kappa$ drops by many orders
# of magnitude: with $T = 1$ on one side and $10^{-6}$ on the other,
# $\kappa$ goes from 1 to $10^{-15}$, and the harmonic mean is $2\times10^{-15}$. The face
# is closed and no heat crosses it, ever.
#
# This is a textbook example of a locally defensible choice that is globally wrong, and it
# produces no error, no warning and no instability — just a simulation in which nothing
# happens.
#
# ### 7b. Spitzer-Härm asks for more heat flux than electrons can carry

# %%
nx_fl = 400
dx_fl = 1.0 / nx_fl
x_fl = (np.arange(nx_fl) + 0.5) * dx_fl
T_fl = 1e7 * np.exp(-((x_fl - 0.5) / 0.02) ** 2) + 1e4         # a laser-steep gradient
rho_fl = np.full(nx_fl, 1e-3)

kappa = spitzer_harm(T_fl)
flux = np.abs(kappa * np.gradient(T_fl, dx_fl))
print(f"peak Spitzer-Harm flux  {flux.max():.3e} W/m^2")
print(f"free-streaming cap      {free_streaming_limit(T_fl, rho_fl, f=0.1).max():.3e} W/m^2"
      f"   -> Spitzer asks for {flux.max() / free_streaming_limit(T_fl, rho_fl, f=0.1).max():.1f}x "
      f"the physical maximum")
print()
print(f"{'f':>6s} {'cells limited':>15s} {'strongest reduction':>21s}")
for f_lim in (0.05, 0.1, 0.3):
    k_lim = limit_conductivity(kappa, T_fl, dx_fl,
                               free_streaming_limit(T_fl, rho_fl, f=f_lim))
    print(f"{f_lim:6.2f} {np.mean(k_lim < kappa * 0.999) * 100:14.1f}% "
          f"{np.min(k_lim / kappa):21.3e}")

fig, ax = plt.subplots(figsize=(7, 4.3))
ax.semilogy(x_fl, flux, label="Spitzer-Härm flux")
for f_lim, style in ((0.05, "--"), (0.1, "-."), (0.3, ":")):
    ax.semilogy(x_fl, free_streaming_limit(T_fl, rho_fl, f=f_lim), "k" + style, lw=1,
                label=f"free streaming, $f$ = {f_lim}")
ax.set(xlabel="x", ylabel=r"heat flux [W/m$^2$]", xlim=(0.4, 0.6),
       title="where the diffusive approximation fails")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# At the steepest point Spitzer-Härm asks for **12.8 times** the free-streaming flux. The
# limiter cuts $\kappa$ to 5.9% of its value there, affecting 6% of the cells — a small
# fraction of the mesh carrying the entire error.
#
# The sensitivity to $f$ is the honest problem: halving $f$ from 0.1 to 0.05 halves the
# surviving conductivity, and $f$ is not measurable from within the fluid model. Published
# laser-plasma results depend on it, and that is why "flux limiter" appears in the methods
# section of essentially every such paper.
#
# ### 7c. Cell explosions at the critical surface

# %%
RHO_C = critical_density(351e-9)
n_las, L_las = 200, 100e-6
dx_las = L_las / n_las
x_las = (np.arange(n_las) + 0.5) * dx_las
rho_las = RHO_C * 3.0 * np.exp(-(L_las - x_las) / 20e-6)       # corona rising to 3x critical
T_las = 1e6 * np.maximum(rho_las / rho_las.max(), 1e-3) ** -0.3
I_0 = 1e18


def width_90(power):
    """How many cells hold 90% of the deposited energy, densest first."""
    s = np.sort(power)[::-1]
    c = np.cumsum(s)
    return int(np.searchsorted(c, 0.9 * c[-1]) + 1)


print(f"critical density at 351 nm = {RHO_C:.3f} kg/m^3 "
      f"(n_c = {RHO_C / sc.m_u:.3e} m^-3), surface at cell "
      f"{int(np.flatnonzero(rho_las >= RHO_C)[0])} of {n_las}")
print()
p_crit = deposit_critical(rho_las, I_0, RHO_C, dx_las)
print(f"{'model':28s} {'peak [W/m^3]':>14s} {'90% within':>12s} {'total [W/m^2]':>15s}")
print(f"{'critical surface':28s} {p_crit.max():14.3e} {width_90(p_crit):10d} c "
      f"{p_crit.sum() * dx_las:15.4e}")
for coeff in (1e18, 1e19, 1e20):
    p_ib, reaching = deposit_bremsstrahlung(rho_las, T_las, I_0, RHO_C, dx_las, coeff=coeff)
    print(f"{f'inverse brems, C = {coeff:.0e}':28s} {p_ib.max():14.3e} "
          f"{width_90(p_ib):10d} c {p_ib.sum() * dx_las:15.4e}   "
          f"peak {p_crit.max() / p_ib.max():5.1f}x lower")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
axes[0].semilogy(x_las * 1e6, rho_las, label=r"$\rho$")
axes[0].axhline(RHO_C, color="r", ls="--", lw=1, label=r"$\rho_c$ (351 nm)")
axes[0].set(xlabel=r"x [$\mu$m]", ylabel=r"$\rho$ [kg/m$^3$]", title="the corona")
axes[1].semilogy(x_las * 1e6, np.maximum(p_crit, 1e10), lw=1.4,
                 label="critical surface: one cell")
for coeff in (1e18, 1e19):
    p_ib, _ = deposit_bremsstrahlung(rho_las, T_las, I_0, RHO_C, dx_las, coeff=coeff)
    axes[1].semilogy(x_las * 1e6, np.maximum(p_ib, 1e10), lw=1.4,
                     label=f"inverse brems, $C$ = {coeff:.0e}")
axes[1].set(xlabel=r"x [$\mu$m]", ylabel=r"deposited power [W/m$^3$]", ylim=(1e18, 1e25),
            title="same total energy, very different peak")
for ax in axes:
    ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# Both models absorb **exactly the same total**, $10^{18}$ W/m² to four digits — the
# critical-surface model is not wrong about energy. It is wrong about where it goes: all of
# it into one cell, at $2\times10^{24}$ W/m³, against $6.5\times10^{22}$ spread over 33
# cells for the gradual model. A factor of **31 in peak deposition**, from the same beam.
#
# That peak is what causes the "cell explosions". The internal energy of one cell jumps,
# its sound speed with it, the CFL condition collapses, and — because the cell is now hugely
# over-pressured relative to its neighbours — it blows apart, driving a spurious shock. A
# code that uses this model has to limit the deposition per step, which is yet another
# unphysical parameter.
#
# Note the absorption coefficient $C$ is itself a knob: at $C = 10^{20}$ the gradual model
# collapses back to within 10% of the single-cell result. Choosing it badly reproduces the
# problem it was meant to solve.
#
# ### 7d. Everything in this notebook has a free parameter
#
# Worth stating plainly, because it is the honest summary of the chapter:
#
# | Model | Free parameter | Set by |
# |---|---|---|
# | Ideal gas EOS | $\gamma$ | physics, for a monatomic gas |
# | Stiffened gas | $\gamma$, $p_\infty$ | a fit to measured data |
# | Tabulated EOS | the table, the interpolant | measurement plus theory |
# | Spitzer-Härm | $\ln\Lambda$ | weakly, a logarithm — forgiving |
# | Flux limiter | $f \in [0.05, 0.3]$ | **nothing within the model** |
# | Critical-surface absorption | $C_A$, a deposition cap | **nothing within the model** |
# | Artificial viscosity (`18`) | a coefficient, or Kuropatenko's none | taste |
#
# The numerical methods of `16`–`20` can be verified against exact solutions, and this
# collection does that throughout. The models in this notebook mostly cannot. They are
# *validated* against experiment, which is a weaker and more expensive thing, and the two
# rows marked "nothing within the model" are where laser-plasma simulation stops being
# predictive and starts being calibrated.

# %% [markdown]
# ## 8. Cost and comparison
#
# | Term | Type | Discretisation | Cost per step |
# |---|---|---|---|
# | Advection / pressure | hyperbolic | explicit, CFL-limited | cheap; a few array passes |
# | Ideal gas EOS | algebraic | pointwise | negligible |
# | Tabulated EOS | algebraic | table lookup + interpolation | **can dominate** |
# | Heat conduction | parabolic | **implicit**, nonlinear | a linear solve, Picard-iterated |
# | Flux-limited conduction | parabolic | implicit, **solved twice** | 2x the above |
# | Laser, critical surface | source | pointwise, one cell | negligible, and dangerous |
# | Laser, ray tracing | source | a geometric march per ray | moderate; parallelises badly |
# | Laser, wave-based | elliptic | a Helmholtz solve | **the most expensive thing in the code** |
#
# The structural point: the hydrodynamics is explicit and cheap, and every *physical* model
# added to it is either implicit, iterative, or both. In a production laser-plasma code the
# conduction solve and the laser package routinely cost more than the hydrodynamics they
# were added to.
#
# That is also why operator splitting is universal here. Solving the coupled
# hyperbolic-parabolic-source system monolithically would be more accurate and nobody does
# it: splitting lets each term use the method it wants, at the cost of a splitting error
# that is first order in $\Delta t$ unless you Strang-split.
#
# **Where the course material goes from here.** Kuchařík's slides continue into the PALE
# code — Fortran, 2D Cartesian and cylindrical, staggered ALE, tabulated EOS, laser
# absorption, flux-limited conduction, two-temperature — and then into simulations of
# experiments at PALS and ELI: disc-impact targets, crater formation, the LICPA scheme.
# Everything in notebooks `16`–`21` is a component of that code, at about a thousandth of
# the line count.

# %% [markdown]
# ## 9. Exercises
#
# 1. Couple the conduction solve of §5 into the Lagrangian step of `18` by operator
#    splitting: hydrodynamics, then conduction, then back. Measure the splitting error by
#    comparing against a run at half the timestep, and then against a Strang-split version.
#    Is the second order worth the extra solve?
# 2. §7a found the harmonic mean closes a nonlinear front. For which physical problem is it
#    the *right* choice? Construct a two-material slab with a conductivity jump of $10^3$,
#    compute the exact steady-state flux, and find which average reproduces it.
# 3. Implement a two-temperature model: separate $T_e$ and $T_i$, each with its own
#    conduction coefficient, coupled by an exchange term $\propto (T_e - T_i)$. For a given
#    exchange rate, how stiff is the coupled system, and does it need its own implicit
#    treatment or will splitting do?
# 4. Replace the single critical-density surface of §7c with a ray-tracing model: launch
#    rays at several angles, refract them at each cell boundary using Snell's law with
#    $n = \sqrt{1 - \rho/\rho_c}$, and deposit by inverse bremsstrahlung along the path.
#    Where do the rays turn, and how does the deposition profile compare with §7c?
#
# ## 10. References
#
# - Kuchařík, *Fluid Simulations of Laser-Produced Plasmas* (`refs/PF2/main.pdf`) — slides
#   37–43: the model system of §1, EOS options, the Spitzer-Härm coefficient of §5, laser
#   absorption and the flux limiter of §7, and the further models of §2.
# - Spitzer, Härm, *Transport phenomena in a completely ionized gas*, Phys. Rev. 89 (1953)
#   977 — the coefficient itself.
# - More, Warren, Young, Zimmerman, *A new quotidian equation of state (QEOS) for hot dense
#   matter*, Phys. Fluids 31 (1988) 3059.
# - Lyon, Johnson, *SESAME: the Los Alamos National Laboratory equation of state database*,
#   LANL report LA-UR-92-3407 (1992).
# - Zeman, Holec, Váchal, *HerEOS: a framework for consistent treatment of the equation of
#   state data*, Comput. Math. Appl. (2019).
# - Shashkov, Steinberg, *Solving diffusion equations with rough coefficients in rough
#   grids*, J. Comput. Phys. 129 (1996) 383 — the support operators method of §2, and
#   directly relevant to §7a.
# - Liska, Kuchařík, in *Proc. EQUADIFF* (2007) — the critical-surface absorption model of
#   §2 and §7c.
# - Chaudhury, Chaturvedi, Phys. Plasmas 13 (2006) 033105 — ray tracing (exercise 4).
# - Nikl, Kuchařík, Limpouch, Liska, Weber, ACM Trans. Math. Software (2019) — wave-based
#   absorption.
# - Implementation: `shared/cfphys/hydro/models.py`.
