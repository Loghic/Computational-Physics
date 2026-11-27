# %% [markdown]
# # 15 — FDTD: Maxwell's equations on the Yee grid
#
# **What this method is for.** Light, radar, antennas, photonic crystals, laser pulses
# hitting a target. FDTD solves Maxwell's curl equations directly in the time domain, on a
# staggered grid, with nothing but nearest-neighbour differences. It is conceptually the
# simplest method in this collection — two update lines — and it is the workhorse of
# computational electromagnetics.
#
# What makes it worth a notebook of its own is **Yee's grid**. Staggering $\mathbf{E}$ and
# $\mathbf{H}$ by half a cell in space *and* half a step in time turns a crude-looking
# first-order scheme into a second-order one that satisfies the divergence constraints
# automatically. It is the clearest example in this collection of a discretisation that is
# right because of its *structure* rather than its order.
#
# **Read before:** `03_fields_continuum` §1, §3 (E and B fields, the Lorentz force),
# `12_fdm` (von Neumann stability, order of accuracy).
# **Related:** `11_pic_tree_codes` — full laser-plasma codes couple FDTD to a particle
# pusher; `21_physics_models` uses the result.

# %%
import numpy as np
import matplotlib.pyplot as plt

from cfphys.pde import (fdtd_1d, gaussian_source, numerical_dispersion,
                        right_moving_pulse)
from cfphys.util import observed_order, use_style

use_style()

# %% [markdown]
# ## 2. Theory
#
# ### The equations
#
# Away from charges, Maxwell's two curl equations are all you need:
#
# $$\frac{\partial \mathbf{H}}{\partial t} = -\frac{1}{\mu}\nabla\times\mathbf{E},
# \qquad
# \frac{\partial \mathbf{E}}{\partial t} = \frac{1}{\varepsilon}\nabla\times\mathbf{H}$$
#
# In 1D with $E_z(x,t)$ and $H_y(x,t)$ these collapse to
#
# $$\frac{\partial E_z}{\partial t} = \frac{1}{\varepsilon}\frac{\partial H_y}{\partial x},
# \qquad
# \frac{\partial H_y}{\partial t} = \frac{1}{\mu}\frac{\partial E_z}{\partial x}$$
#
# a pair of coupled first-order equations — the hyperbolic case of
# `01_math_toolkit` §6. Eliminating either field gives the wave equation, but **you do not
# want to do that**: the first-order system is what the staggered grid is built for.
#
# ### Yee's grid
#
# Yee's 1966 idea was to put the two fields in different places, in space and in time:
#
# ```
#    E_z        E_z        E_z        E_z          integer nodes,  integer times
#         H_y        H_y        H_y               half nodes,     half time steps
#    |----|----|----|----|----|----|----|
#    j   j+½  j+1  j+1½ j+2  j+2½ j+3
# ```
#
# Then each update is a **centred** difference even though it only reaches to the immediate
# neighbour:
#
# $$H_y^{\,n+1/2}_{\,j+1/2} = H_y^{\,n-1/2}_{\,j+1/2}
# + \frac{\Delta t}{\mu\,\Delta x}\left(E_z^{\,n}_{\,j+1} - E_z^{\,n}_{\,j}\right)$$
# $$E_z^{\,n+1}_{\,j} = E_z^{\,n}_{\,j}
# + \frac{\Delta t}{\varepsilon\,\Delta x}\left(H_y^{\,n+1/2}_{\,j+1/2} - H_y^{\,n+1/2}_{\,j-1/2}\right)$$
#
# Four properties follow, and all four are consequences of the staggering rather than of
# cleverness in the stencil:
#
# 1. **Second-order accurate** in space and time, from a two-point stencil.
# 2. **Fully explicit** — no solve, ever. Each field is updated from the other.
# 3. **$\nabla\cdot\mathbf{D} = 0$ and $\nabla\cdot\mathbf{B} = 0$ are preserved exactly**,
#    to round-off, for all time. They are never imposed; the grid makes the discrete
#    divergence identically zero.
# 4. **Time-reversible** — the leapfrog structure, the same one as velocity Verlet in `06`.
#
# ### Stability
#
# Von Neumann analysis (`12_fdm` §2) gives the Courant condition. In $d$ dimensions
#
# $$S = \frac{c\,\Delta t}{\Delta x} \le \frac{1}{\sqrt{d}}$$
#
# so $S \le 1$ in 1D, $1/\sqrt{2}$ in 2D, $1/\sqrt{3}$ in 3D. The physical reading is the
# one from `01_math_toolkit` §7: light must not cross more than one cell per step.
#
# ### Numerical dispersion — the error that actually matters
#
# In vacuum all frequencies travel at exactly $c$. On the grid they do not. Substituting a
# plane wave into the update equations gives the **numerical dispersion relation**
#
# $$\sin\!\left(\frac{\omega\Delta t}{2}\right) = S\,\sin\!\left(\frac{k\Delta x}{2}\right)$$
#
# against the exact $\omega = ck$. Two consequences:
#
# - **Short wavelengths travel too slowly.** A pulse — made of many wavelengths — spreads
#   and develops trailing ripples. The error accumulates with propagation distance, so a
#   simulation that looks fine over ten wavelengths can be useless over a thousand.
# - **At $S = 1$ in 1D the relation becomes exact** for every $k$. This is the **magic time
#   step**: the scheme reproduces d'Alembert's solution to machine precision. It has no
#   analogue in 2D or 3D, which is why real FDTD always has dispersion error and why
#   "cells per wavelength" is the number practitioners argue about. Twenty is the usual rule
#   of thumb; §6 shows where it comes from.

# %% [markdown]
# ## 3. The core algorithm
#
# Two lines. From `cfphys/pde/fdtd.py`:

# %%
def fdtd_step_inline(ez, hy, courant, eps):
    """One Yee step. hy sits half a cell and half a step away from ez."""
    hy += courant * (ez[1:] - ez[:-1])                        # H from curl E
    ez[1:-1] += courant / eps[1:-1] * (hy[1:] - hy[:-1])      # E from curl H
    return ez, hy


print("that is the entire method")
print("\nnote what is absent: no matrix, no solve, no iteration.")

# %% [markdown]
# ## 4. Minimal example: a pulse crossing a dielectric interface
#
# Vacuum on the left, $\varepsilon_r = 4$ (so $n = 2$) on the right. A Gaussian pulse
# arrives; part transmits and slows down, part reflects. The Fresnel coefficients are known,
# so this is a check rather than a demonstration.

# %%
n_cells = 600
interface = 300
eps_r = np.ones(n_cells)
eps_r[interface:] = 4.0

ez, hy, frames = fdtd_1d(n_cells, 700, courant=0.5,
                         source=gaussian_source(60, 70, 18), eps_r=eps_r,
                         boundary="mur", sample_every=5)

picks = [20, 50, 75, 100, 125]
fig, axes = plt.subplots(len(picks), 1, figsize=(9, 7), sharex=True)
for ax, k in zip(axes, picks):
    ax.plot(frames[k], lw=1.1)
    ax.axvspan(interface, n_cells, color="C1", alpha=0.12)
    ax.set(ylabel=f"$t$ = {k * 5}", ylim=(-0.8, 0.8))
axes[-1].set_xlabel("cell")
axes[0].set_title("Gaussian pulse meeting $\\varepsilon_r = 4$ (shaded)")
plt.tight_layout()
plt.show()

n1, n2 = 1.0, 2.0
r_theory = (n1 - n2) / (n1 + n2)
t_theory = 2 * n1 / (n1 + n2)
late = frames[-1]
print(f"Fresnel (normal incidence):")
print(f"  reflection coefficient r = (n1-n2)/(n1+n2) = {r_theory:+.4f}")
print(f"  transmission           t = 2n1/(n1+n2)     = {t_theory:+.4f}")
print(f"\nmeasured from the simulation:")
print(f"  reflected peak  {late[:interface].min():+.4f}  (sign flip expected since n2 > n1)")
print(f"  transmitted peak {late[interface:].max():+.4f}")

# %% [markdown]
# The reflected pulse is inverted, as Fresnel requires when entering a denser medium, and
# the transmitted pulse is visibly compressed — its wavelength shortened by $n = 2$ while
# its frequency is unchanged.

# %% [markdown]
# ## 5. Numerical dispersion, predicted and measured
#
# The dispersion relation is the thing to understand about FDTD. Plot it first, then measure
# it.

# %%
k_dx = np.linspace(1e-6, np.pi, 400)
cells_per_wavelength = 2 * np.pi / k_dx

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for s_val, colour in ((1.0, "C2"), (0.9, "C0"), (0.5, "C1"), (0.2, "C3")):
    axes[0].plot(cells_per_wavelength, numerical_dispersion(s_val, k_dx),
                 color=colour, lw=1.3, label=f"$S$ = {s_val}")
axes[0].axhline(1.0, color="k", ls=":", lw=0.8)
axes[0].set(xlim=(2, 40), ylim=(0.75, 1.02), xlabel="cells per wavelength",
            ylabel="$v_{\\mathrm{phase}} / c$", title="Numerical phase velocity")
axes[0].axvline(20, color="grey", ls="--", lw=1)
axes[0].text(20.5, 0.80, "the usual\nrule of thumb", fontsize=7, color="grey")
axes[0].legend(fontsize=8)

for s_val, colour in ((0.9, "C0"), (0.5, "C1"), (0.2, "C3")):
    err = np.abs(numerical_dispersion(s_val, k_dx) - 1.0)
    axes[1].loglog(cells_per_wavelength, err, color=colour, lw=1.3, label=f"$S$ = {s_val}")
axes[1].loglog(cells_per_wavelength, 1.0 / cells_per_wavelength**2, "k--", lw=1,
               label="$\\mathcal{O}(N_\\lambda^{-2})$")
axes[1].set(xlim=(4, 200), xlabel="cells per wavelength", ylabel="$|v_p/c - 1|$",
            title="Second order, as promised")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"{'cells/wavelength':>18}{'S = 1.0':>11}{'S = 0.9':>11}{'S = 0.5':>11}{'S = 0.2':>11}")
for n_lambda in (4, 8, 10, 20, 40, 80):
    k = 2 * np.pi / n_lambda
    vals = [numerical_dispersion(s, np.array([k]))[0] for s in (1.0, 0.9, 0.5, 0.2)]
    print(f"{n_lambda:>18}" + "".join(f"{v:>11.6f}" for v in vals))

# %% [markdown]
# At $S = 1$ the phase velocity is exactly $c$ at every wavelength — the magic time step,
# visible as a flat line. Everywhere else the error grows as the grid coarsens, and at four
# cells per wavelength even $S = 0.9$ is 2% slow. Over a thousand wavelengths of propagation
# that is a phase error of twenty full cycles: the wave arrives at completely the wrong time.
#
# ### Measuring it
#
# Drive the grid with a continuous sine wave, let it reach steady state, and measure the
# wavelength actually present on the grid.

# %%
def measure_phase_velocity(n_lambda, courant, n_cells_m=1200, periods=14):
    """Inject a sine of known period, measure the spatial wavelength on the grid."""
    period_steps = n_lambda / courant
    # long enough for the wave to cross the whole measurement window, plus the ramp
    steps = int(max(period_steps * periods, 950 / courant + 4 * period_steps))

    def src(n):
        ramp = min(1.0, n / (3 * period_steps))
        return 20, ramp * np.sin(2 * np.pi * n / period_steps)

    ez_m, _, _ = fdtd_1d(n_cells_m, steps, courant=courant, source=src,
                         boundary="mur", sample_every=steps)
    window = ez_m[200:900]
    spectrum = np.abs(np.fft.rfft(window * np.hanning(len(window))))
    k_index = np.argmax(spectrum[1:]) + 1
    lambda_measured = len(window) / k_index
    return lambda_measured / n_lambda          # v_p / c, since frequency is fixed


print(f"{'cells/wavelength':>18}{'S':>7}{'measured v_p/c':>17}{'theory':>11}{'diff':>10}")
for n_lambda in (6, 8, 12, 20):
    for s_val in (0.5, 0.9):
        measured = measure_phase_velocity(n_lambda, s_val)
        theory = numerical_dispersion(s_val, np.array([2 * np.pi / n_lambda]))[0]
        print(f"{n_lambda:>18}{s_val:>7.1f}{measured:>17.4f}{theory:>11.4f}"
              f"{abs(measured - theory):>10.4f}")

# %% [markdown]
# The measured velocities track the analytic dispersion relation. The small residual is the
# finite resolution of the FFT bin — the measurement is quantised, not the physics.

# %% [markdown]
# ## 6. Convergence
#
# Refining the grid at fixed $S$ means refining $\Delta t$ in proportion, so both errors
# shrink together and the scheme should be second order overall.

# %%
def propagation_error(n_lambda, courant=0.5, distance_wavelengths=10):
    """Phase error after propagating a fixed physical distance."""
    v_num = numerical_dispersion(courant, np.array([2 * np.pi / n_lambda]))[0]
    return abs(v_num - 1.0) * distance_wavelengths * 2 * np.pi     # radians of phase slip


lambdas = np.array([4, 8, 16, 32, 64, 128], dtype=float)
errs = np.array([propagation_error(n) for n in lambdas])

fig, ax = plt.subplots()
ax.loglog(1.0 / lambdas, errs, "o-", label="phase error after 10 wavelengths")
ax.loglog(1.0 / lambdas, errs[0] * (lambdas[0] / lambdas) ** 2, "k--", lw=1,
          label="$\\mathcal{O}(\\Delta x^2)$")
ax.axhline(0.1, color="crimson", ls=":", lw=1, label="0.1 rad tolerance")
ax.set(xlabel="$\\Delta x / \\lambda$", ylabel="accumulated phase error [rad]",
       title="How many cells per wavelength do you need?")
ax.legend(fontsize=8)
plt.show()

print(f"measured order: {observed_order(1.0 / lambdas, errs):.3f}   (expect 2)\n")
print(f"{'cells/wavelength':>18}{'after 10 λ':>14}{'after 100 λ':>14}{'after 1000 λ':>15}")
for n_lambda in (8, 10, 20, 40, 80):
    row = [propagation_error(n_lambda, distance_wavelengths=d) for d in (10, 100, 1000)]
    print(f"{n_lambda:>18}" + "".join(f"{v:>14.4f}" for v in row))

# %% [markdown]
# This table is the practical content of the whole notebook. Twenty cells per wavelength is
# fine for ten wavelengths of propagation and useless for a thousand — the phase error
# exceeds a full radian. **The required resolution depends on how far the wave travels, not
# just on the wavelength**, which is why long-haul problems (fibre optics, radar over
# terrain) need either very fine grids or higher-order schemes.

# %% [markdown]
# ## 7. Failure modes
#
# ### 7a. Violating the Courant condition
#
# $S$ slightly above 1 and the highest grid mode grows geometrically — the same mechanism as
# `12_fdm` §7a and `01_math_toolkit` §7.

# %%
fig, ax = plt.subplots()
print(f"{'S':>7}{'max |Ez| after 400 steps':>28}")
for s_val, style in ((0.5, "-"), (0.99, "-"), (1.0, "-"), (1.01, "--"), (1.05, "--")):
    ez_s, _, frames_s = fdtd_1d(300, 400, courant=s_val,
                                source=gaussian_source(50, 40, 12),
                                boundary="pec", sample_every=10)
    peaks = np.abs(frames_s).max(axis=1)
    ax.semilogy(np.arange(len(peaks)) * 10, np.maximum(peaks, 1e-12), style, lw=1.2,
                label=f"$S$ = {s_val}")
    print(f"{s_val:>7.2f}{np.abs(ez_s).max():>28.3e}")
ax.set(xlabel="step", ylabel="max $|E_z|$", title="Past $S = 1$ the field detonates")
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# $S = 1.00$ is marginally stable and exact; $S = 1.01$ reaches $10^{60}$. There is no
# gradual degradation — the condition is a cliff edge.
#
# ### 7b. An absorbing boundary that reflects
#
# Most electromagnetic problems are open: the wave should leave and not come back. A naive
# boundary (PEC — set $E = 0$) is a perfect mirror, and the reflection comes back through
# your domain disguised as physics.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, bc, title in ((axes[0], "pec", "PEC: a perfect mirror"),
                      (axes[1], "mur", "Mur: first-order absorbing")):
    _, _, fr = fdtd_1d(400, 900, courant=0.5, source=gaussian_source(60, 70, 18),
                       boundary=bc, sample_every=10)
    for k, alpha_ in ((20, 1.0), (45, 0.7), (70, 0.5), (88, 0.35)):
        ax.plot(fr[k], lw=1.1, alpha=alpha_, label=f"$t$ = {k * 10}")
    ax.set(xlabel="cell", ylabel="$E_z$", ylim=(-0.7, 0.7), title=title)
    ax.legend(fontsize=7)
plt.tight_layout()
plt.show()

print(f"{'boundary':>10}{'peak |Ez| after the pulse should have left':>46}")
for bc in ("pec", "mur"):
    ez_b, _, _ = fdtd_1d(400, 900, courant=0.5, source=gaussian_source(60, 70, 18),
                         boundary=bc)
    print(f"{bc:>10}{np.abs(ez_b).max():>46.5f}")
print("\nMur absorbs ~99.9% at normal incidence; PEC absorbs nothing.")

# %% [markdown]
# The PEC run has a pulse still bouncing around long after it should have left. Mur's
# first-order condition works by assuming the wave arrives exactly perpendicular at speed
# $c$ — true here, not true in general, which is why production codes use a **perfectly
# matched layer** (PML): an artificial absorbing material that is reflectionless at every
# angle and frequency.
#
# ### 7c. Accumulated dispersion masquerading as physics
#
# The subtlest FDTD failure. A short pulse contains many wavelengths; the short ones lag,
# and over distance the pulse slows, spreads and loses amplitude. It looks like dispersion
# in the medium — and the medium is vacuum.
#
# To see it cleanly, start from an exact right-moving pulse as *initial data* rather than
# injecting it from a source, propagate a fixed distance, and compare against the exact
# translate.

# %%
n_prop = 1200
start, travel = 200, 600

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, spread, title in ((axes[0], 3.0, "narrow pulse (~3 cells wide)"),
                          (axes[1], 15.0, "wide pulse (well resolved)")):
    x_prop = np.arange(n_prop, dtype=float)
    ax.plot(x_prop, np.exp(-0.5 * ((x_prop - start - travel) / spread) ** 2),
            "k", lw=2.5, alpha=0.3, label="exact")
    for s_val, colour in ((1.0, "C2"), (0.5, "C1")):
        ez0, hy0 = right_moving_pulse(n_prop, start, spread)
        ez_p, _, _ = fdtd_1d(n_prop, int(round(travel / s_val)), courant=s_val,
                             ez0=ez0, hy0=hy0, boundary="mur")
        ax.plot(x_prop, ez_p, color=colour, lw=1.2, label=f"$S$ = {s_val}")
    ax.set(xlabel="cell", ylabel="$E_z$", xlim=(start + travel - 90, start + travel + 60),
           title=title)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"pulse starts at cell {start}, travels {travel} cells\n")
print(f"{'spread':>8}{'S':>7}{'peak cell':>12}{'lag':>7}{'amplitude':>12}{'max error':>12}")
for spread in (3.0, 6.0, 15.0):
    for s_val in (1.0, 0.5):
        ez0, hy0 = right_moving_pulse(n_prop, start, spread)
        ez_p, _, _ = fdtd_1d(n_prop, int(round(travel / s_val)), courant=s_val,
                             ez0=ez0, hy0=hy0, boundary="mur")
        x_prop = np.arange(n_prop, dtype=float)
        exact_p = np.exp(-0.5 * ((x_prop - start - travel) / spread) ** 2)
        peak = int(np.argmax(ez_p))
        print(f"{spread:>8.0f}{s_val:>7.1f}{peak:>12}{peak - (start + travel):>7}"
              f"{ez_p.max():>12.4f}{np.abs(ez_p - exact_p).max():>12.2e}")

# %% [markdown]
# At the magic time step the pulse lands exactly where it should at any width. At
# $S = 0.5$ the narrow pulse **arrives late and short**, with a visible trailing tail — all
# of it numerical. The wide pulse is unaffected, because it has almost no energy at the
# wavelengths where the dispersion relation goes wrong.
#
# Someone reporting "pulse broadening and slowing in vacuum" would be reporting their grid.
# The defence is the table in §6: decide how far the wave must travel, decide your
# phase-error budget, and pick the resolution from those two numbers rather than from habit.

# %% [markdown]
# ## 8. Cost and comparison
#
# | | **FDTD** | Finite elements (`14`) | Frequency-domain (MoM / BEM) |
# |---|---|---|---|
# | Domain | time | time or frequency | frequency only |
# | Mesh | structured Cartesian | any, including curved | surfaces only |
# | Per step | $\mathcal{O}(N)$, no solve | solve each step | dense solve, $\mathcal{O}(N^3)$ |
# | Broadband response | **one run plus an FFT** | one run per frequency | one solve per frequency |
# | Curved or thin geometry | staircasing | **exact** | exact |
# | Nonlinear or dispersive media | **easy** | harder | very hard |
# | Memory | one grid | matrix + factors | dense matrix |
#
# **FDTD's real advantage is breadth, not speed.** Because it runs in the time domain, one
# simulation with a short pulse gives the response at *every* frequency in the pulse's
# spectrum — one run instead of hundreds. Combined with the absence of any linear solve, that
# is why it dominates broadband problems.
#
# Its weakness is geometry. A curved metal surface on a Cartesian grid becomes a staircase,
# and the staircase scatters. Conformal FDTD variants patch this; finite elements avoid it
# entirely, which is why antenna and waveguide work with complicated cross-sections is often
# done with FEM instead.
#
# **In practice** nobody writes their own 3D FDTD for production. [Meep](https://meep.readthedocs.io/)
# is the standard open-source implementation, and CF1's lecture 9 is a tour of it. What this
# notebook is for is knowing what Meep is doing, what $S$ and "cells per wavelength" mean,
# and why your answer is wrong when it is wrong.

# %% [markdown]
# ## 9. Exercises
#
# 1. Add a lossy medium ($\sigma > 0$) and verify the skin depth
#    $\delta = \sqrt{2/(\omega\mu\sigma)}$ by measuring the decay of a steady wave inside it.
# 2. Build a quarter-wave antireflection coating: a layer of index $\sqrt{n_1 n_2}$ and
#    thickness $\lambda/4n$ between vacuum and $\varepsilon_r = 4$. Confirm the reflection
#    vanishes at the design wavelength, and measure how quickly it returns off-design.
# 3. Implement a one-dimensional PML and compare its reflection coefficient against Mur's
#    over a range of frequencies. Mur should be excellent at one frequency and mediocre
#    elsewhere; PML should be uniformly good.
# 4. Extend to 2D (the TM mode: $E_z$, $H_x$, $H_y$) and verify the Courant limit becomes
#    $S \le 1/\sqrt{2}$. Then show there is no magic time step in 2D by measuring the phase
#    velocity along a grid axis and along the diagonal — the numerical dispersion is
#    *anisotropic*.
#
# ## 10. References
#
# - Klimo, *Počítačová fyzika 1*, lectures 7–9 (`refs/2025/lekce7.pptx`, `lekce8.pptx`,
#   `lekce9.pptx`) — computational electromagnetics, finite differences and numerical
#   dispersion (lecture 8 covers the $c\Delta t > \Delta z$ argument of §2 directly), and
#   Meep in lecture 9.
# - `refs/Literatura/Computational Electromagnetics.tar` — `CEMmethods.pdf`,
#   *Numerical Methods in Photonics*, and *Survey of Current Computational Electromagnetics
#   Techniques and Software* for the comparison in §8.
# - Yee, *Numerical solution of initial boundary value problems involving Maxwell's equations
#   in isotropic media*, IEEE Trans. Antennas Propag. 14 (1966) 302 — the grid.
# - Scherer, *Computational Physics*, 3rd ed. — ch. 20 (waves): §20.4 discretisation of space
#   and time, §20.7 two-variable methods including the leapfrog scheme, which is the Yee
#   scheme in disguise.
# - Reference implementation: `refs/2025/Priklady/FDTD/fdtd1d.py` and `finitedifference.py`.
# - Implementation: `shared/cfphys/pde/fdtd.py`.
