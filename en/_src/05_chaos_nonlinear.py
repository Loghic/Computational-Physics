# %% [markdown]
# # 05 — Chaos: maps, bifurcations, Lyapunov exponents
#
# **What this is for.** A deterministic system with no randomness in it at all can still be
# unpredictable. Not "complicated" — genuinely unpredictable, in the specific sense that any
# uncertainty in the initial state, however small, grows exponentially until it fills the
# whole attractor. This notebook makes that quantitative, with the one-line equation that
# does it most cheaply.
#
# It matters for the rest of the collection in a way that is easy to miss: it is the reason
# a molecular dynamics trajectory is meaningless as a *prediction* while remaining perfectly
# valid as a *sample*. Notebook `06` asserted that in passing. Here it is measured.
#
# **Read before:** `02_mechanics_statphys` §2–§3 (phase space, energy conservation),
# `01_math_toolkit` §3 (round-off error).
# **Feeds into:** `06`/`07` (why MD trajectories diverge and why it does not matter),
# `09` (ergodicity — the assumption that time averages equal ensemble averages).

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

from cfphys.chaos import (bifurcation, integrate_rk4, logistic, logistic_prime,
                          lorenz_rhs, lyapunov, orbit, shannon_entropy)
from cfphys.util import use_style

use_style()

# %% [markdown]
# ## 2. Theory
#
# ### The simplest possible nonlinear system
#
# The logistic map is a population model: next year's population is proportional to this
# year's (more parents, more offspring) and to how much room is left (crowding kills).
# Scale the population to $x \in [0, 1]$ and that is
#
# $$x_{n+1} = r\,x_n(1 - x_n)$$
#
# One variable, one parameter, one multiplication. It has no business being complicated.
#
# ### Fixed points and their stability
#
# A fixed point satisfies $x^* = f(x^*)$. For the logistic map, $x^* = 0$ and
# $x^* = 1 - 1/r$. Whether an orbit settles onto one is decided by the derivative there:
# perturb by $\delta$ and after one step the perturbation is $f'(x^*)\delta$. So
#
# $$|f'(x^*)| < 1 \;\Rightarrow\; \text{stable}, \qquad |f'(x^*)| > 1 \;\Rightarrow\; \text{unstable}$$
#
# With $f'(x) = r(1 - 2x)$, the non-zero fixed point has $f'(x^*) = 2 - r$, which is stable
# for $1 < r < 3$. At $r = 3$ it crosses $-1$ and the system does not become unstable — it
# becomes *periodic*, oscillating between two values. That is a **period-doubling
# bifurcation**, and it then happens again, and again, at ever-closer values of $r$, until
# at $r_\infty \approx 3.5699$ the period is infinite and the motion is chaotic.
#
# ### Feigenbaum's constant
#
# The spacing between successive doublings shrinks by a universal factor:
#
# $$\delta = \lim_{n\to\infty}\frac{r_n - r_{n-1}}{r_{n+1} - r_n} = 4.669201609\dots$$
#
# "Universal" is meant literally. It is the same number for *any* map with a smooth quadratic
# maximum — and it has been measured in dripping taps, convecting fluids and electronic
# oscillators. §6 measures it here.
#
# ### The Lyapunov exponent
#
# The definition of chaos that you can actually compute. Start two orbits a distance
# $\delta_0$ apart and watch the gap:
#
# $$|\delta_n| \approx |\delta_0|\,e^{\lambda n}, \qquad
# \lambda = \lim_{n\to\infty}\frac{1}{n}\sum_{i=0}^{n-1}\ln\left|f'(x_i)\right|$$
#
# The sum form is the useful one — one orbit, no second trajectory needed. The sign is the
# whole answer:
#
# | $\lambda$ | Meaning |
# |---|---|
# | $< 0$ | nearby orbits converge — a stable fixed point or cycle |
# | $= 0$ | marginal — exactly at a bifurcation |
# | $> 0$ | **chaos** — exponential sensitivity to initial conditions |
#
# At $r = 4$ the logistic map is exactly solvable and $\lambda = \ln 2$ precisely. That gives
# a hard number to check an implementation against, which §6 uses.
#
# ### Entropy as a measure of exploration
#
# $\lambda$ says how fast information about the initial condition is destroyed. Shannon
# entropy says how much of the state space the orbit ends up occupying:
#
# $$S = -\sum_i p_i \ln p_i$$
#
# with $p_i$ the fraction of time spent in bin $i$. This is the same formula as the thermal
# entropy of `02` §7, doing the same job — counting how many possibilities are genuinely in
# play. A period-4 cycle visits exactly 4 bins and gives $S = \ln 4$ exactly.

# %% [markdown]
# ## 3. The core algorithm
#
# Both of these are three lines. From `cfphys/chaos/maps.py`:

# %%
def logistic_inline(x, r):
    return r * x * (1.0 - x)


def lyapunov_inline(r, n=20000, discard=1000, x0=0.4):
    """lambda = <ln |f'(x)|> along one orbit. Vectorised over r."""
    r = np.asarray(r, dtype=float)
    x = np.full(r.shape, x0, dtype=float)
    for _ in range(discard):                       # let the orbit reach the attractor
        x = logistic_inline(x, r)
    total = np.zeros(r.shape)
    for _ in range(n):
        x = logistic_inline(x, r)
        total += np.log(np.abs(r * (1.0 - 2.0 * x)) + 1e-300)
    return total / n


print(f"lambda(r=4)   = {float(lyapunov_inline(4.0)):.6f}")
print(f"exact ln 2    = {np.log(2):.6f}")
assert np.isclose(float(lyapunov_inline(4.0)), float(lyapunov(4.0)))
print("\ninline and cfphys implementations agree")

# %% [markdown]
# ## 4. Minimal example: four values of $r$
#
# The same map, the same starting point, four parameter values.

# %%
fig, axes = plt.subplots(1, 4, figsize=(13, 2.9), sharey=True)
for ax, r in zip(axes, (2.8, 3.3, 3.5, 3.9)):
    seq = orbit(logistic, 0.4, 60, r)
    ax.plot(seq, ".-", ms=4, lw=0.8)
    lam = float(lyapunov(r))
    ax.set(title=f"$r$ = {r},  $\\lambda$ = {lam:+.3f}", xlabel="$n$", ylim=(0, 1))
axes[0].set_ylabel("$x_n$")
plt.tight_layout()
plt.show()

for r in (2.8, 3.3, 3.5, 3.9):
    tail = orbit(logistic, 0.4, 2000, r, discard=2000)
    print(f"r = {r}:  distinct values in the attractor ~ "
          f"{len(np.unique(np.round(tail, 6))):5d},  lambda = {float(lyapunov(r)):+.4f}")

# %% [markdown]
# A fixed point, then period 2, then period 4, then — at $r = 3.9$ — an orbit that never
# repeats, with thousands of distinct values and a positive Lyapunov exponent. Nothing
# about the equation changed except one number.

# %% [markdown]
# ## 5. The bifurcation diagram
#
# Plot the attractor itself as a function of $r$: for each $r$, iterate long enough to settle
# and then record where the orbit goes.

# %%
r_values = np.linspace(2.5, 4.0, 3000)
rs, xs = bifurcation(r_values, n_keep=250, n_discard=800)

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(rs, xs, ",", color="k", alpha=0.25)
ax.set(xlabel="$r$", ylabel="attractor $x$", xlim=(2.5, 4.0), ylim=(0, 1),
       title="The logistic map's route to chaos")
ax.axvline(3.5699456, color="crimson", ls="--", lw=1)
ax.text(3.575, 0.05, "$r_\\infty$", color="crimson")
ax.grid(False)
plt.show()

# %% [markdown]
# Three things to notice, each of which took someone a career:
#
# 1. **The cascade is self-similar.** Zoom into any fork and you see the whole diagram again.
#    That is what makes $\delta$ universal.
# 2. **Chaos is not uniform.** Inside the chaotic region there are clean vertical gaps —
#    *periodic windows*. The widest, near $r = 3.83$, is a period-3 cycle; by the
#    Li–Yorke theorem, period 3 implies the existence of every other period too.
# 3. **It ends abruptly at $r = 4$.** Beyond that, orbits escape to $-\infty$.

# %% [markdown]
# ## 6. Measuring the constants
#
# ### The Lyapunov exponent across the diagram
#
# Overlay $\lambda(r)$ on the bifurcation structure. Every place the diagram forks,
# $\lambda$ touches zero; everywhere it is chaotic, $\lambda > 0$; every periodic window
# shows up as a sharp dive back below zero.

# %%
r_fine = np.linspace(2.5, 4.0, 2000)
lam = lyapunov(r_fine, n=6000, discard=1000)

fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                         gridspec_kw={"height_ratios": [2, 1]})
axes[0].plot(rs, xs, ",", color="k", alpha=0.22)
axes[0].set(ylabel="attractor $x$", ylim=(0, 1), title="Attractor and its Lyapunov exponent")
axes[0].grid(False)

axes[1].axhline(0, color="crimson", lw=1)
axes[1].fill_between(r_fine, 0, lam, where=lam > 0, color="C3", alpha=0.45, label="$\\lambda>0$: chaos")
axes[1].fill_between(r_fine, 0, lam, where=lam <= 0, color="C0", alpha=0.45, label="$\\lambda\\leq 0$: periodic")
axes[1].plot(r_fine, lam, "k", lw=0.7)
axes[1].set(xlabel="$r$", ylabel="$\\lambda$", ylim=(-2.2, 1.0), xlim=(2.5, 4.0))
axes[1].legend(fontsize=8, loc="lower left")
plt.tight_layout()
plt.show()

print(f"lambda at r = 4.0 : {float(lyapunov(4.0, n=200000)):.8f}")
print(f"exact ln 2        : {np.log(2):.8f}")

# %% [markdown]
# ### Feigenbaum's $\delta$, measured
#
# Locating the bifurcation points directly is awkward because $\lambda \to 0$ slowly there.
# The standard trick is to find the **superstable** parameter values $R_n$ instead — those
# where $x = 1/2$ (the map's maximum, where $f' = 0$) is itself a member of the cycle. These
# are isolated roots, easy to bracket, and they obey the same scaling law.

# %%
def superstable_residual(r, n):
    """f^(2^n)(1/2) - 1/2. Zero exactly at the superstable parameter of period 2^n."""
    x = 0.5
    for _ in range(2 ** n):
        x = logistic(x, r)
    return x - 0.5


R, lo = [], 1.0
for n in range(8):
    grid = np.linspace(lo + 1e-9, 3.5699457, 40000)
    vals = np.array([superstable_residual(r, n) for r in grid])
    crossing = np.nonzero(np.diff(np.sign(vals)))[0]
    if not len(crossing):
        break
    i = crossing[0]
    R.append(brentq(superstable_residual, grid[i], grid[i + 1], args=(n,)))
    lo = R[-1]

R = np.array(R)
gaps = np.diff(R)
ratios = gaps[:-1] / gaps[1:]

print(f"{'period':>8}{'R_n':>16}{'ratio':>12}")
for n, r_n in enumerate(R):
    ratio = f"{ratios[n - 1]:.5f}" if 0 < n <= len(ratios) else ""
    print(f"{2 ** n:>8}{r_n:>16.10f}{ratio:>12}")
print(f"\nmeasured delta -> {ratios[-1]:.5f}")
print(f"Feigenbaum        4.66920161")

# %% [markdown]
# Four correct digits from an eight-line computation. The convergence is itself geometric:
# each extra doubling buys roughly one more digit, and the limit is approached from both
# sides.

# %% [markdown]
# ## 7. Failure modes — what chaos does to your arithmetic
#
# ### 7a. Round-off is an initial condition
#
# Two orbits that differ only in the last bit of a double. In a non-chaotic system that
# difference stays in the last bit forever. Here it reaches $\mathcal{O}(1)$ in about 50
# iterations.

# %%
r = 3.9
x_a, x_b = 0.4, 0.4 + 1e-16
n_steps = 120
sep = np.empty(n_steps)
for i in range(n_steps):
    x_a, x_b = logistic(x_a, r), logistic(x_b, r)
    sep[i] = abs(x_a - x_b)

lam_r = float(lyapunov(r))
steps = np.arange(n_steps)

fig, ax = plt.subplots()
ax.semilogy(steps, np.maximum(sep, 1e-18), lw=1, label="measured separation")
ax.semilogy(steps, 1e-16 * np.exp(lam_r * steps), "--", color="crimson",
            label=f"$10^{{-16}}e^{{\\lambda n}}$, $\\lambda$ = {lam_r:.3f}")
ax.axhline(1.0, color="grey", ls=":", lw=1)
ax.set(xlabel="iteration $n$", ylabel="$|x_a - x_b|$", ylim=(1e-18, 10),
       title="A one-bit difference, amplified")
ax.legend(fontsize=8)
plt.show()

crossed = int(np.argmax(sep > 0.1))
print(f"initial difference        : 1e-16  (one ulp)")
print(f"iterations to reach 0.1   : {crossed}")
print(f"predicted ln(1e15)/lambda : {np.log(1e15) / lam_r:.0f}")

# %% [markdown]
# The measured growth tracks $e^{\lambda n}$ until it saturates at the size of the
# attractor. And the prediction works: the number of iterations before all predictive power
# is gone is $\ln(1/\delta_0)/\lambda$, nothing more.
#
# **The consequence for everything else in this collection.** A molecular dynamics
# simulation is chaotic in exactly this sense — $\lambda > 0$ for a Lennard-Jones liquid.
# After a few thousand steps your trajectory has no relationship to the one you would have
# got in exact arithmetic. Notebook `06` §6 said this; now you can see why.
#
# What rescues MD is the **shadowing property**: although your computed trajectory is not
# the one starting from *your* initial condition, it stays close to a true trajectory
# starting from some *nearby* initial condition. Since you did not care which particular
# microstate you started in, a valid sample from the ensemble is all you ever needed. This
# is also why conserved quantities still matter — energy conservation is a property of the
# whole family of trajectories, so it remains a meaningful check when individual positions
# have stopped being meaningful.

# %% [markdown]
# ### 7b. The transient contaminates the average
#
# $\lambda$ is defined as a limit along the *attractor*, but an orbit starts off the
# attractor and takes a while to arrive. Average over those early iterations too and the
# answer is badly biased — and biased in the dangerous direction, towards zero, which makes
# strongly periodic behaviour look marginal.

# %%
r_window = np.linspace(3.82, 3.86, 600)          # around the period-3 window
converged = lyapunov(r_window, n=20000, discard=2000)

fig, ax = plt.subplots()
for n_iter, style in [(20, ":"), (50, "-."), (200, "--")]:
    ax.plot(r_window, lyapunov(r_window, n=n_iter, discard=0), style, lw=1.1,
            label=f"n = {n_iter}, no transient discarded")
ax.plot(r_window, converged, "k", lw=1.4, label="n = 20,000, transient discarded")
ax.axhline(0, color="crimson", lw=0.7)
ax.set(xlabel="$r$", ylabel="$\\lambda$", title="Averaging over the transient flattens the window")
ax.legend(fontsize=8)
plt.show()

print(f"{'settings':>34}{'min lambda':>14}")
for n_iter in (20, 50, 200, 2000):
    lam_w = lyapunov(r_window, n=n_iter, discard=0)
    print(f"{f'n = {n_iter}, discard = 0':>34}{lam_w.min():>14.4f}")
print(f"{'n = 20,000, discard = 2,000':>34}{converged.min():>14.4f}   <- the real value")

# %% [markdown]
# At $n = 20$ the window reads $\lambda \approx -0.23$ — a factor of nine too weak, and
# close enough to zero to be mistaken for marginal behaviour. The window is genuinely there
# the whole time; the average simply has not forgotten where the orbit started.
#
# The general lesson is `01_math_toolkit` §3 in another guise: a converged-looking number is
# not a converged number, and the only way to find out is to vary the thing you are
# converging in.
#
# ### 7c. You cannot resolve all the windows
#
# A subtler trap. Count the periodic windows in the chaotic region by scanning $r$ and
# asking how often $\lambda < 0$. The answer depends entirely on how finely you scan — and
# it keeps growing.

# %%
for n_samples in (300, 1000, 4000, 12000):
    grid = np.linspace(3.5, 4.0, n_samples)
    lam_scan = lyapunov(grid, n=5000, discard=1000)
    print(f"{n_samples:>6,} samples over r in [3.5, 4.0]:  "
          f"{int(np.sum(lam_scan < -0.1)):>5} periodic windows found")

# %% [markdown]
# The count never settles, because the periodic windows are **dense**: between any two of
# them there is another. No finite scan can enumerate them, and any statement of the form
# "the fraction of $r$ that is chaotic" needs measure theory rather than a `for` loop. (The
# answer, due to Jakobson, is that the chaotic set has positive measure — so chaos is not a
# knife-edge coincidence — while the periodic windows are dense but of small total measure.)

# %% [markdown]
# ## 8. Comparison: maps versus flows
#
# A one-dimensional map can be chaotic. A one-dimensional *continuous* system cannot — a
# trajectory on a line cannot cross itself, so it can only converge or diverge. You need
# three dimensions before a flow can be chaotic, which is why the Lorenz system is the
# standard example:
#
# $$\dot x = \sigma(y - x), \qquad \dot y = x(\rho - z) - y, \qquad \dot z = xy - \beta z$$
#
# The dissipation is what makes it interesting: volumes in phase space contract, so
# everything collapses onto a set of zero volume — and yet trajectories on that set never
# repeat. That object is a **strange attractor**.
#
# Note the integrator choice. `cfphys.chaos.integrate_rk4` is fourth-order Runge-Kutta, not
# the symplectic Verlet of `06`. The Lorenz system is dissipative — there is no energy to
# conserve — so accuracy is what matters and RK4 is the right tool. The opposite trade from
# molecular dynamics.

# %%
traj = integrate_rk4(lorenz_rhs, [1.0, 1.0, 1.0], dt=0.004, steps=15000)
traj_b = integrate_rk4(lorenz_rhs, [1.0 + 1e-9, 1.0, 1.0], dt=0.004, steps=15000)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
axes[0].plot(traj[:, 0], traj[:, 2], lw=0.35, color="C0")
axes[0].set(xlabel="$x$", ylabel="$z$", title="The Lorenz attractor")
axes[0].grid(False)

t = np.arange(len(traj)) * 0.004
axes[1].semilogy(t, np.linalg.norm(traj - traj_b, axis=1) + 1e-18, lw=0.8)
axes[1].set(xlabel="time", ylabel="separation", title="Two starts, $10^{-9}$ apart")
plt.tight_layout()
plt.show()

print(f"phase-space volume contraction rate: {-(10 + 1 + 8 / 3):.4f} per unit time")
print(f"separation at t = 0 : 1.0e-09")
print(f"separation at t = 20: {np.linalg.norm(traj[5000] - traj_b[5000]):.3e}")
print(f"separation at t = 60: {np.linalg.norm(traj[-1] - traj_b[-1]):.3e}")

# %% [markdown]
# ### Entropy across the diagram
#
# Finally, the Shannon entropy of the attractor — how much of $[0, 1]$ the orbit actually
# occupies. It is zero on a fixed point, exactly $\ln k$ on a period-$k$ cycle, and large
# in the chaotic bands.

# %%
r_ent = np.linspace(2.5, 4.0, 700)
ent = np.array([shannon_entropy(orbit(logistic, 0.4, 8000, r, discard=2000), bins=64)
                for r in r_ent])

fig, ax = plt.subplots()
ax.plot(r_ent, ent, lw=0.8)
for k, label in ((1, "$\\ln 1$"), (2, "$\\ln 2$"), (4, "$\\ln 4$"), (8, "$\\ln 8$")):
    ax.axhline(np.log(k), color="crimson", ls=":", lw=0.9)
    ax.text(2.52, np.log(k) + 0.04, label, color="crimson", fontsize=8)
ax.set(xlabel="$r$", ylabel="Shannon entropy $S$ (nats)",
       title="Entropy jumps by $\\ln 2$ at every period doubling")
plt.show()

for r_check, expect in ((2.8, "fixed point"), (3.3, "period 2"), (3.5, "period 4"), (3.9, "chaotic")):
    s = shannon_entropy(orbit(logistic, 0.4, 8000, r_check, discard=2000), bins=64)
    print(f"r = {r_check}: S = {s:.4f}   ({expect}; ln 2 = {np.log(2):.4f}, ln 4 = {np.log(4):.4f})")

# %% [markdown]
# The staircase is exact: each period doubling doubles the number of occupied bins and so
# adds precisely $\ln 2$ to the entropy. This is the cleanest possible illustration of what
# entropy measures — not disorder, but the logarithm of the number of states genuinely in
# play, exactly as in `02` §7.

# %% [markdown]
# ## 9. Exercises
#
# 1. The tent map $x_{n+1} = r\min(x, 1-x)$ has a *corner*, not a smooth maximum. Compute
#    its bifurcation diagram and Lyapunov exponent. Do you get Feigenbaum's $\delta$? What
#    does the answer say about what "universality" is actually a statement about?
# 2. Verify the period-3 window numerically: at $r = 3.83$, find the three points of the
#    cycle by solving $f^3(x) = x$, and confirm $|{(f^3)}'| < 1$ there.
# 3. §7a predicted the predictability horizon as $\ln(1/\delta_0)/\lambda$. Test it: for
#    $r \in \{3.6, 3.7, 3.9, 4.0\}$ measure how many iterations it takes a $10^{-16}$
#    perturbation to reach 0.1, and plot against $1/\lambda$. Is the slope what you expect?
# 4. Estimate the largest Lyapunov exponent of the Lennard-Jones liquid from notebook `06`:
#    run two simulations whose initial positions differ by $10^{-10}$ and fit the growth of
#    the phase-space separation. Then compute the predictability horizon in reduced time
#    units and compare it with the length of a typical run.
#
# ## 10. References
#
# - Scherer, *Computational Physics*, 3rd ed. — ch. 22 is the direct source: §22.1.1 fixed
#   points and stability, §22.1.2 the Lyapunov exponent, §22.1.3 the logistic map,
#   §22.1.4 its fixed points, §22.1.5 the bifurcation diagram. §22.2–22.5 continue into
#   population dynamics, Lotka–Volterra and reaction–diffusion systems.
# - Stickler & Schachinger, *Basic Concepts in Computational Physics*, 2nd ed. — the
#   dynamical-systems material, and the ODE chapters behind `integrate_rk4`.
# - Feigenbaum, *Quantitative universality for a class of nonlinear transformations*,
#   J. Stat. Phys. 19 (1978) 25 — where $\delta$ comes from.
# - Lorenz, *Deterministic nonperiodic flow*, J. Atmos. Sci. 20 (1963) 130 — §8's system.
# - Implementation: `shared/cfphys/chaos/maps.py`, `shared/cfphys/chaos/flows.py`.
