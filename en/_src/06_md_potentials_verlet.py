# %% [markdown]
# # 06 — Molecular dynamics I: pair potentials and velocity Verlet
#
# **What this method is for.** Molecular dynamics answers a simple question: if I know the
# force between every pair of particles, and I know where they all start, where are they
# later? There is no statistics and no randomness — you integrate Newton's equations for a
# few hundred particles and let thermodynamics emerge from the trajectory. It is the most
# direct simulation method in this collection, and the one whose failure modes are the most
# instructive.
#
# **Read before:** `01_math_toolkit` §1–§2 (Taylor expansion, order of accuracy),
# `02_mechanics_statphys` §1–§3 (Newton's laws, phase space, energy conservation).
# **Next:** `07_md_thermostats_rdf` adds temperature control and structural analysis.
# **Contrast with:** `09_metropolis_markov` reaches the same equilibrium averages by
# sampling instead of by integrating.

# %%
import time

import numpy as np
import matplotlib.pyplot as plt

from cfphys.md import cubic_lattice, maxwell_velocities, remove_drift, lj_forces, lj_potential
from cfphys.md import velocity_verlet, kinetic_energy, run
from cfphys.util import observed_order, use_style

use_style()
rng = np.random.default_rng(2024)

# %% [markdown]
# ## 2. Theory
#
# ### The pair potential
#
# Two neutral atoms attract weakly at distance and repel ferociously up close. The
# Lennard-Jones potential is the standard cheap model of that:
#
# $$U(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6}\right]$$
#
# - The $r^{-6}$ term is **London dispersion** — fluctuating dipoles attracting. This one is
#   physically derived.
# - The $r^{-12}$ term is **Pauli repulsion** — electron clouds refusing to overlap. The
#   exponent 12 has no physical justification whatsoever; it was chosen because it is the
#   square of 6 and so is cheap to compute. It is steep, which is all that matters.
#
# $\varepsilon$ sets the depth of the well and $\sigma$ the distance where $U$ crosses zero.
# The minimum sits at $r = 2^{1/6}\sigma \approx 1.122\,\sigma$.
#
# ### Reduced units
#
# Everything below sets $\varepsilon = \sigma = m = 1$. Lengths are then in units of
# $\sigma$, energies in units of $\varepsilon$, and time in units of
# $\sigma\sqrt{m/\varepsilon}$. This is not laziness: it keeps every number near 1, so you
# can see at a glance when a result is wrong, and it means one simulation describes argon,
# krypton and xenon at once.
#
# ### From potential to motion
#
# The force is minus the gradient of the potential — see `01_math_toolkit` §4:
#
# $$\mathbf{F}_i = -\nabla_i U = \sum_{j \neq i} \frac{24\varepsilon}{r_{ij}^2}\left[2\left(\frac{\sigma}{r_{ij}}\right)^{12} - \left(\frac{\sigma}{r_{ij}}\right)^{6}\right]\mathbf{r}_{ij}$$
#
# and then it is just $\mathbf{F} = m\mathbf{a}$, $N$ times over.
#
# ### Why velocity Verlet, and not something "better"
#
# The obvious scheme is explicit Euler. It is a disaster here, and the reason matters.
# Newton's equations are **Hamiltonian**: they conserve energy and they preserve volume in
# phase space. Explicit Euler preserves neither — it pumps energy in every step, so a
# simulation that should run for a million steps boils instead.
#
# Velocity Verlet is **symplectic**: it exactly conserves a slightly-wrong energy, which
# stays close to the true energy forever. The error oscillates about a constant rather than
# accumulating. Concretely, the step is
#
# $$\mathbf{v}_{n+1/2} = \mathbf{v}_n + \tfrac{1}{2}\Delta t\, \mathbf{a}_n$$
# $$\mathbf{x}_{n+1} = \mathbf{x}_n + \Delta t\, \mathbf{v}_{n+1/2}$$
# $$\mathbf{v}_{n+1} = \mathbf{v}_{n+1/2} + \tfrac{1}{2}\Delta t\, \mathbf{a}_{n+1}$$
#
# — half a kick, a full drift, then the other half kick with the *new* forces. It is
# second-order accurate, time-reversible, and needs only one force evaluation per step.
# A fourth-order Runge-Kutta is more accurate per step and still unusable for long MD runs,
# because it is not symplectic and costs four force evaluations.
#
# ### Periodic boundaries and the minimum image convention
#
# A few hundred particles in a box are nearly all surface. Periodic boundary conditions fix
# this: the box is tiled infinitely, and each particle interacts with the *nearest copy* of
# every other particle — the minimum image convention:
#
# $$\Delta x \leftarrow \Delta x - L\,\mathrm{round}(\Delta x / L)$$
#
# This is only consistent if the cutoff satisfies $r_c < L/2$; otherwise a particle would
# see two images of the same neighbour.
#
# ### The cutoff, and why it must be shifted
#
# $U$ decays fast, so it is truncated at $r_c = 2.5\sigma$ (where $U \approx -0.0163$,
# about 1.6% of the well depth). But truncating leaves a **step** in the potential: a pair
# drifting across $r_c$ sees its energy jump discontinuously, which injects energy. The fix
# is to subtract the value at the cutoff,
#
# $$U_{\text{shift}}(r) = U(r) - U(r_c) \quad \text{for } r < r_c,$$
#
# so the potential goes smoothly to zero. §7 shows what happens if you forget.

# %% [markdown]
# ## 3. The core algorithm
#
# Everything above reduces to these two functions. They are reproduced here verbatim from
# `cfphys/md/lj.py` and `cfphys/md/verlet.py` — this is the method, the rest of the notebook
# is just looking at it.

# %%
def lj_forces_inline(pos, box, rcut=2.5, shift=True):
    """Forces on every particle and the total potential energy."""
    dr = pos[:, None, :] - pos[None, :, :]        # all pair separations, (N, N, dim)
    dr = dr - box * np.round(dr / box)            # minimum image
    r2 = np.einsum("ijk,ijk->ij", dr, dr)
    np.fill_diagonal(r2, np.inf)                  # no self-interaction

    inside = (r2 < rcut * rcut) & (r2 > 0.0)
    inv2 = np.zeros_like(r2)
    np.divide(1.0, r2, out=inv2, where=inside)    # masked: no divide by zero
    inv6 = inv2 ** 3

    coef = 24.0 * inv2 * inv6 * (2.0 * inv6 - 1.0)   # |F|/r for each pair
    forces = np.einsum("ij,ijk->ik", coef, dr)

    u = 4.0 * inv6 * (inv6 - 1.0)
    if shift:
        c6 = rcut ** -6.0
        u = np.where(inside, u - 4.0 * c6 * (c6 - 1.0), 0.0)
    return forces, 0.5 * float(np.sum(u))         # 0.5: every pair counted twice


def velocity_verlet_inline(pos, vel, forces, dt, force_fn):
    """One symplectic step: half kick, drift, recompute forces, half kick."""
    vel_half = vel + 0.5 * dt * forces
    pos = pos + dt * vel_half
    forces, potential = force_fn(pos)
    vel = vel_half + 0.5 * dt * forces
    return pos, vel, forces, potential


# the shared implementations agree with these to round-off
_p, _b = cubic_lattice(3, 0.8)
assert np.allclose(lj_forces_inline(_p, _b)[0], lj_forces(_p, _b)[0])
print("inline and cfphys implementations agree")

# %% [markdown]
# ## 4. Minimal runnable example
#
# 125 particles on a cubic lattice at reduced density $\rho = 0.8$ and temperature
# $T = 1.0$ — a dense Lennard-Jones liquid, near argon's triple point.

# %%
n_side, density, temperature, dt = 5, 0.8, 1.0, 0.004

pos, box = cubic_lattice(n_side, density)
vel = remove_drift(maxwell_velocities(len(pos), temperature, rng=rng))
force_fn = lambda p: lj_forces(p, box)

print(f"N = {len(pos)} particles in a box of edge {box:.3f} sigma")
print(f"cutoff 2.5 < L/2 = {box / 2:.3f}  ->  minimum image is consistent")

pos, vel, history = run(pos, vel, dt, steps=3000, force_fn=force_fn, sample_every=10)
print(f"\nrun of 3000 steps = {3000 * dt:.1f} reduced time units")

# %% [markdown]
# ## 5. Behaviour and diagnostics
#
# The diagnostic for MD is the energy trace. Kinetic and potential energy should slosh back
# and forth — the lattice melts, converting potential into kinetic — while their **sum**
# stays flat. A flat total energy is the single best evidence that an MD code is correct.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))

t = history["step"] * dt
axes[0].plot(t, history["kinetic"], label="kinetic")
axes[0].plot(t, history["potential"], label="potential")
axes[0].plot(t, history["total"], "k", lw=2, label="total")
axes[0].set(xlabel="time", ylabel="energy", title="Energy exchanges, total holds")
axes[0].legend()

e0 = history["total"][0]
axes[1].plot(t, (history["total"] - e0) / abs(e0))
axes[1].set(xlabel="time", ylabel="$(E - E_0) / |E_0|$",
            title="Relative drift: bounded, not growing")
plt.tight_layout()
plt.show()

drift = np.ptp(history["total"]) / abs(e0)
print(f"relative energy drift over the whole run: {drift:.3e}")
print(f"instantaneous temperature at the end:     {2 * history['kinetic'][-1] / (3 * len(pos)):.3f}")

# %% [markdown]
# The right-hand plot is the one that matters. The error wanders inside a band and does not
# escape it — that band is the "slightly wrong energy" that the symplectic integrator
# conserves exactly. Compare with explicit Euler:

# %%
def run_euler(pos, vel, dt, steps, force_fn, sample_every=10):
    """Explicit Euler, for contrast only. Do not use this for anything real."""
    forces, potential = force_fn(pos)
    rows = []
    for step in range(steps + 1):
        if step % sample_every == 0:
            k = kinetic_energy(vel)
            rows.append((step, k + potential))
        pos_new = pos + dt * vel
        vel = vel + dt * forces
        pos = pos_new
        forces, potential = force_fn(pos)
    return np.array(rows)


p0, box2 = cubic_lattice(4, 0.6)
v0 = remove_drift(maxwell_velocities(len(p0), 0.5, rng=np.random.default_rng(7)))
ff = lambda p: lj_forces(p, box2)

_, _, hv = run(p0.copy(), v0.copy(), 0.002, 1500, ff, sample_every=10)
he = run_euler(p0.copy(), v0.copy(), 0.002, 1500, ff, sample_every=10)

fig, ax = plt.subplots()
ax.plot(hv["step"] * 0.002, hv["total"], label="velocity Verlet")
ax.plot(he[:, 0] * 0.002, he[:, 1], label="explicit Euler")
ax.set(xlabel="time", ylabel="total energy",
       title="Same timestep, same forces, same initial state")
ax.legend()
plt.show()

print(f"Verlet drift : {np.ptp(hv['total']) / abs(hv['total'][0]):.3e}")
print(f"Euler  drift : {np.ptp(he[:, 1]) / abs(he[0, 1]):.3e}")

# %% [markdown]
# Euler's energy climbs without bound. Both schemes have local error $\mathcal{O}(\Delta t^2)$
# — on paper they look comparable. The difference is entirely structural: one respects the
# geometry of Hamiltonian flow and the other does not.

# %% [markdown]
# ## 6. Convergence and stability
#
# Two separate questions, often confused:
#
# 1. **How accurate is a trajectory?** Velocity Verlet is second order: halve $\Delta t$ and
#    the position error after a fixed time should drop by four.
# 2. **How large can $\Delta t$ be before the scheme fails?** That is a stability limit, set
#    by the stiffest motion in the system — here, two particles deep in the repulsive core.
#
# For (1), measure on a **smooth** problem: two particles oscillating in the potential well,
# started near the minimum so the separation never approaches $r_c$. This matters. In the
# full liquid the measured order collapses to about 1, because the truncated potential leaves
# a jump in the *force* at $r_c$, and every pair that crosses it injects a non-smooth kick.
# Order is a statement about smooth problems; verify it on one, then use the scheme on the
# rough problem knowing what it is capable of.

# %%
box_c = 40.0                                   # large enough that the cutoff never matters
pos0 = np.array([[19.4, 20.0, 20.0], [20.6, 20.0, 20.0]])   # near the LJ minimum, 1.2 apart
vel0 = np.array([[0.0, 0.10, 0.0], [0.0, -0.10, 0.0]])      # a gentle bound oscillation
ff_c = lambda p: lj_forces(p, box_c)
t_final = 2.0


def integrate_to(dt):
    p, v = pos0.copy(), vel0.copy()
    f, _ = ff_c(p)
    for _ in range(round(t_final / dt)):
        p, v, f, _ = velocity_verlet(p, v, f, dt, ff_c)
    return p


reference = integrate_to(t_final / 163840)
dts = t_final / np.array([160, 320, 640, 1280, 2560])
errs = np.array([np.abs(integrate_to(dt) - reference).max() for dt in dts])

print(f"measured order: {observed_order(dts, errs):.3f}   (expect 2)")

fig, ax = plt.subplots()
ax.loglog(dts, errs, "o-", label="measured")
ax.loglog(dts, errs[0] * (dts / dts[0]) ** 2, "k--", lw=1, label="$\\mathcal{O}(\\Delta t^2)$")
ax.set(xlabel="$\\Delta t$", ylabel="max position error at $t = 2$",
       title="Velocity Verlet is second order in the trajectory")
ax.legend()
plt.show()

# %% [markdown]
# Now (2): scan the timestep and watch the energy drift. Note that the *trajectory* is
# hopeless long before the *energy* is — a few thousand steps in, no MD trajectory tracks
# the true one. That is fine, because MD is used for statistical averages, not for
# predicting where particle 57 will be. Energy conservation is the quantity that must hold.

# %%
p0, box3 = cubic_lattice(4, 0.8)
v0 = remove_drift(maxwell_velocities(len(p0), 1.0, rng=np.random.default_rng(3)))
ff3 = lambda p: lj_forces(p, box3)

rows = []
for dt_scan in [0.001, 0.002, 0.004, 0.008, 0.012, 0.016, 0.02]:
    _, _, h = run(p0.copy(), v0.copy(), dt_scan, 600, ff3, sample_every=20)
    rows.append((dt_scan, np.ptp(h["total"]) / abs(h["total"][0])))
scan = np.array(rows)

fig, ax = plt.subplots()
ax.loglog(scan[:, 0], scan[:, 1], "o-")
ax.set(xlabel="$\\Delta t$", ylabel="relative energy drift",
       title="Usable timestep: drift grows like $\\Delta t^2$ until it doesn't")
plt.show()

for dt_scan, d in scan:
    flag = "  <- unusable" if d > 1e-2 else ""
    print(f"  dt = {dt_scan:.3f}   drift = {d:.2e}{flag}")

# %% [markdown]
# The conventional choice for Lennard-Jones is $\Delta t \approx 0.005$ in reduced units,
# which the scan supports: drift stays near $10^{-4}$, and there is a safety margin before
# things degrade.

# %% [markdown]
# ## 7. Failure modes — break it deliberately
#
# Three ways to get plausible-looking nonsense out of this code.

# %% [markdown]
# ### 7a. Timestep past the stability limit
#
# With $\Delta t$ too large, a particle takes a step deep into its neighbour's repulsive
# core, feels an enormous force, and is launched. The energy does not drift — it explodes.

# %%
p0, box4 = cubic_lattice(4, 0.8)
v0 = remove_drift(maxwell_velocities(len(p0), 1.0, rng=np.random.default_rng(5)))
ff4 = lambda p: lj_forces(p, box4)

fig, ax = plt.subplots()
for dt_bad, label in [(0.005, "0.005 (fine)"), (0.03, "0.03 (marginal)"), (0.06, "0.06 (blows up)")]:
    _, _, h = run(p0.copy(), v0.copy(), dt_bad, 400, ff4, sample_every=5)
    ax.semilogy(h["step"] * dt_bad, np.abs(h["total"]), label=f"$\\Delta t$ = {label}")
ax.set(xlabel="time", ylabel="|total energy|", title="Past the stability limit, energy detonates")
ax.legend()
plt.show()

# %% [markdown]
# Note the y-axis is logarithmic. This is the same geometric growth as the CFL violation in
# `01_math_toolkit` §7 — the mechanism differs, the signature is identical.

# %% [markdown]
# ### 7b. Forgetting the minimum image convention
#
# Drop the `round` term and particles near opposite walls stop seeing each other as
# neighbours. The box stops being periodic and silently becomes a box with hard, invisible
# edges — the forces are simply wrong, with no error message.

# %%
def lj_forces_no_mic(pos, box, rcut=2.5):
    """Deliberately broken: no minimum image."""
    dr = pos[:, None, :] - pos[None, :, :]
    r2 = np.einsum("ijk,ijk->ij", dr, dr)
    np.fill_diagonal(r2, np.inf)
    inside = r2 < rcut * rcut
    inv2 = np.where(inside, 1.0 / r2, 0.0)
    inv6 = inv2 ** 3
    coef = 24.0 * inv2 * inv6 * (2.0 * inv6 - 1.0)
    return np.einsum("ij,ijk->ik", coef, dr), 0.0


p, bx = cubic_lattice(4, 0.8)
p = p + 0.05 * np.random.default_rng(1).standard_normal(p.shape)
f_ok, _ = lj_forces(p, bx)
f_bad, _ = lj_forces_no_mic(p, bx)

worst = np.abs(f_ok - f_bad).sum(axis=1).argmax()
print(f"particle {worst}:")
print(f"  correct force : {f_ok[worst]}")
print(f"  without MIC   : {f_bad[worst]}")
print(f"\nparticles with a materially wrong force: "
      f"{int((np.abs(f_ok - f_bad).max(axis=1) > 1e-6).sum())} of {len(p)}")
print(f"net force on the system, correct : {np.abs(f_ok.sum(axis=0)).max():.2e}  (must be ~0)")
print(f"net force on the system, broken  : {np.abs(f_bad.sum(axis=0)).max():.2e}")

# %% [markdown]
# Newton's third law guarantees the net force on an isolated system is zero. It still is
# here, because the bug is symmetric — which is exactly why this one survives casual
# testing. The energy trace also looks plausible. The only thing that is wrong is the
# physics: the system has surfaces it should not have.

# %% [markdown]
# ### 7c. Truncating without shifting
#
# A pair crossing $r_c$ jumps by $U(r_c) = -0.0163$. Each such event injects energy. With
# a few hundred particles crossing constantly, the total drifts steadily upward.

# %%
r = np.linspace(0.95, 3.2, 500)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))

axes[0].plot(r, lj_potential(r, shift=False), label="truncated, not shifted")
axes[0].plot(r, lj_potential(r, shift=True), label="truncated and shifted")
axes[0].axvline(2.5, color="grey", ls=":", lw=1)
axes[0].set(xlabel="$r$", ylabel="$U(r)$", ylim=(-1.2, 1.0),
            title="The step at $r_c$ is small but relentless")
axes[0].legend(fontsize=8)

p0, box5 = cubic_lattice(4, 0.85)
v0 = remove_drift(maxwell_velocities(len(p0), 1.2, rng=np.random.default_rng(9)))
for shift_on, label in [(True, "shifted"), (False, "not shifted")]:
    ff5 = lambda p, s=shift_on: lj_forces(p, box5, shift=s)
    _, _, h = run(p0.copy(), v0.copy(), 0.004, 4000, ff5, sample_every=20)
    axes[1].plot(h["step"] * 0.004, (h["total"] - h["total"][0]) / abs(h["total"][0]), label=label)
axes[1].set(xlabel="time", ylabel="$(E - E_0)/|E_0|$", title="Unshifted cutoff leaks energy")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# Shifting fixes the energy but not the force, which still has a discontinuity at $r_c$.
# For most purposes that is tolerable; where it is not, the usual answer is a smooth
# switching function that tapers both to zero over the last half-sigma.

# %% [markdown]
# ## 8. Cost and comparison
#
# The all-pairs force loop is $\mathcal{O}(N^2)$: every particle against every other. That
# is the dominant cost of any MD step — the integrator itself is $\mathcal{O}(N)$ and
# effectively free.

# %%
sizes, times = [], []
for n_side_c in (4, 5, 6, 7, 8, 9, 10, 11):
    p, b = cubic_lattice(n_side_c, 0.8)
    reps = 10 if len(p) < 400 else 3
    t0 = time.perf_counter()
    for _ in range(reps):
        lj_forces(p, b)
    sizes.append(len(p))
    times.append((time.perf_counter() - t0) / reps)

sizes, times = np.array(sizes), np.array(times)
# fit only the larger sizes: below a few hundred particles, numpy call overhead dominates
big = sizes >= 200
print(f"measured scaling exponent (N >= 200): {observed_order(sizes[big], times[big]):.2f}   (expect ~2)")

fig, ax = plt.subplots()
ax.loglog(sizes, times, "o-", label="measured")
ref = times[big][0] * (sizes / sizes[big][0]) ** 2
ax.loglog(sizes, ref, "k--", lw=1, label="$\\mathcal{O}(N^2)$")
ax.set(xlabel="number of particles $N$", ylabel="seconds per force evaluation",
       title="All-pairs cost")
ax.legend()
plt.show()

# %% [markdown]
# **When $\mathcal{O}(N^2)$ is the wrong answer.**
#
# | Approach | Cost | Use when |
# |---|---|---|
# | All pairs (this notebook) | $\mathcal{O}(N^2)$ | $N \lesssim 10^3$, or the potential has no cutoff |
# | Cell lists / Verlet lists | $\mathcal{O}(N)$ | short-ranged potential, large $N$ — the standard production choice |
# | Barnes-Hut tree (`11`) | $\mathcal{O}(N \log N)$ | long-ranged $1/r$ forces, where no cutoff is legitimate |
# | Particle-in-Cell (`11`) | $\mathcal{O}(N + M \log M)$ | plasmas: fields on a mesh, particles pushed by them |
#
# The key distinction is **range**. Lennard-Jones decays as $r^{-6}$, so truncation at
# $2.5\sigma$ is defensible and cell lists give linear scaling. Gravity and the Coulomb force
# decay as $r^{-1}$: the number of neighbours inside radius $r$ grows like $r^3$, so distant
# particles contribute as much as near ones and a cutoff is simply wrong. That is the entire
# reason tree codes exist — see notebook `11`.
#
# A note on constants: the C++ version of this loop in `cpp/lj_md.cpp` is roughly 100x faster
# than a naive Python triple loop, and roughly comparable to the vectorised numpy above.
# Notebook `04` measures all three.

# %% [markdown]
# ## 9. Exercises
#
# 1. Implement a cell list: divide the box into cells of edge $\ge r_c$ and only check
#    neighbouring cells. Reproduce the scaling plot in §8 and show you get a slope near 1.
#    At what $N$ does it start beating all-pairs, and why is the crossover so late?
# 2. The initial lattice is a crystal, not a liquid. Measure how long melting takes: plot
#    mean squared displacement against time and find where it stops being flat.
# 3. Replace Lennard-Jones with the purely repulsive WCA potential (LJ truncated at the
#    minimum $2^{1/6}\sigma$ and shifted up by $\varepsilon$). Does the system still condense
#    into a liquid? What does that tell you about which term drives the phase behaviour?
# 4. Velocity Verlet is time-reversible in exact arithmetic. Run 1000 steps forward, negate
#    all velocities, run 1000 more, and measure how close you get to the start. Then do it
#    with $\Delta t$ twice as large. What is actually limiting the recovery?
#
# ## 10. References
#
# - Scherer, *Computational Physics*, 3rd ed. — §13.11 (Verlet methods, including the
#   Liouville-operator derivation and error accumulation), §16.1 (simulation of a
#   Lennard-Jones fluid), §15.2 (force fields).
# - Stickler & Schachinger, *Basic Concepts in Computational Physics*, 2nd ed. — the
#   molecular dynamics chapter, for the statistical-mechanics framing.
# - Klimo, *Počítačová fyzika 1*, lecture 2 (`refs/2025/lekce2.pptx`) — initialisation,
#   the simulation loop, force evaluation.
# - `refs/Literatura/MD1final.pdf`, `MD2final.pdf`, and *Molecular Simulations:
#   Fundamentals and Practice* — the course's own MD notes.
# - Reference implementations: `refs/2025/Priklady/LJMD.ipynb`, `Verlet.ipynb`.
