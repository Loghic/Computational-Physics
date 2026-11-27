# %% [markdown]
# # 10 — Monte Carlo particle transport
#
# **What this method is for.** A particle enters a material. It scatters, loses energy,
# changes direction, scatters again — thousands of times, each event random. You want to
# know where the energy ends up, what fraction comes back out, how deep it penetrates.
# There is a transport equation for this (Boltzmann's), it is a seven-dimensional
# integro-differential equation, and almost nobody solves it directly. Instead you simulate
# individual particles and count.
#
# This is Monte Carlo used not as an integration trick but as a *simulation of a genuinely
# stochastic process*. It is how radiation dose is calculated for cancer treatment, how
# scanning electron microscopes are designed, and how reactor shielding is specified.
#
# **Read before:** `08_monte_carlo_sampling` (inversion sampling, $1/\sqrt{N}$),
# `02_mechanics_statphys` §5 (distributions over directions).
# **Related:** `05_chaos_nonlinear` §8 (a random walk is the diffusive limit of chaos),
# `11_pic_tree_codes` (the other way to push many particles).

# %%
import numpy as np
import matplotlib.pyplot as plt

from cfphys.mc import (MATERIALS, mean_free_path, random_walk, russian_roulette,
                       rutherford_cross_section, simulate_electrons, stopping_power)
from cfphys.util import observed_order, use_style

use_style()
rng = np.random.default_rng(31)

# %% [markdown]
# ## 2. Theory
#
# ### The assumptions that make it work
#
# Monte Carlo transport rests on a specific physical picture, and it is worth being explicit
# because it fails when the picture does:
#
# 1. Particles are **independent** — dilute enough that they do not interact with each other,
#    only with the medium. (This is exactly what fails in a plasma, which is why notebook
#    `11` exists.)
# 2. Interactions are **local and instantaneous** — point-like collisions separated by
#    straight free flights.
# 3. The medium is **unchanged** by the passage of particles.
# 4. Interaction probabilities are described by **cross sections** $\sigma$, known in advance.
#
# ### Mean free path and how far a particle flies
#
# A cross section is an effective target area per scattering centre. With $n$ centres per
# unit volume, the probability of interacting in a distance $\mathrm{d}s$ is
# $n\sigma\,\mathrm{d}s$, so survival decays exponentially and the **mean free path** is
#
# $$\lambda = \frac{1}{n\sigma} = \frac{A}{N_A \rho \sigma}$$
#
# The distance to the next collision is exponentially distributed, which is sampled by
# inversion (`08` §2) in one line:
#
# $$s = -\lambda \ln \xi, \qquad \xi \sim U(0,1)$$
#
# ### Scattering angles
#
# The deflection comes from the differential cross section. For electrons, the **screened
# Rutherford** model gives a polar angle that can also be sampled by inversion:
#
# $$\cos\theta = 1 - \frac{2\alpha\xi}{1 + \alpha - \xi}, \qquad \alpha = \frac{3.4\times10^{-3}\,Z^{0.67}}{E}$$
#
# with $E$ in keV. The azimuthal angle is uniform on $[0, 2\pi)$. The screening parameter
# $\alpha$ matters: it cuts off the Rutherford divergence at small angles, which would
# otherwise make the total cross section infinite.
#
# **A trap worth naming.** Isotropic in 3D means $\cos\theta$ uniform on $[-1, 1]$, *not*
# $\theta$ uniform on $[0, \pi]$. Getting this wrong concentrates particles at the poles,
# and it is one of the most common bugs in transport codes. §7 shows it.
#
# ### Energy loss: the continuous slowing down approximation
#
# Elastic scattering changes direction. Energy is lost separately, to a huge number of small
# ionisation events — far too many to simulate individually. CSDA replaces them with a
# smooth drag, the **stopping power** $\mathrm{d}E/\mathrm{d}s$, in Bethe's form:
#
# $$\frac{\mathrm{d}E}{\mathrm{d}s} = -78500\,\frac{Z\rho}{A\,E}\ln\!\left(\frac{1.166(E + 0.85J)}{J}\right) \ \ [\text{keV/cm}]$$
#
# where $J$ is the mean ionisation potential. Integrating $\mathrm{d}s = \mathrm{d}E / |{\mathrm{d}E}/{\mathrm{d}s}|$
# from the initial energy down to zero gives the **CSDA range** — the total path length a
# particle travels before stopping. Note that this is path length, not depth: a particle
# that scatters a lot ends up much shallower than its range.
#
# ### Variance reduction
#
# Plain ("analogue") Monte Carlo simulates every particle faithfully. That is wasteful when
# you care about a rare outcome — the particles that reach deep into a shield are a tiny
# fraction, and $1/\sqrt{N}$ on a tiny fraction is hopeless. Two standard fixes, both of
# which keep the estimator unbiased by tracking a **statistical weight** per particle:
#
# - **Russian roulette** — kill low-weight particles with probability $1-p$, and multiply
#   the survivors' weight by $1/p$. Expected weight is preserved; the bookkeeping is cheaper.
# - **Splitting** — the opposite: split an important particle into $k$ copies of weight
#   $w/k$. More samples where they matter.
# - **Condensed history** — lump many small-angle deflections into one effective step
#   using a multiple-scattering theory. This is what makes electron transport tractable at
#   all; a single-scattering code like the one here is the reference, not the workhorse.

# %% [markdown]
# ## 3. The core algorithm
#
# The entire transport loop, from `cfphys/mc/transport.py`:

# %%
def transport_loop_sketch(energy, direction, position, material_fns, rng):
    """The structure of every Monte Carlo transport code.

    Not run here — the full version with geometry and scoring is `simulate_electrons`.
    """
    while energy > material_fns["e_cut"]:
        lam = material_fns["mean_free_path"](energy)
        step = -lam * np.log(rng.random())                  # inversion sampling, 08 §2

        position = position + step * direction
        energy -= material_fns["stopping_power"](energy) * step     # CSDA

        if material_fns["escaped"](position):
            return "escaped", position, energy

        alpha = material_fns["screening"](energy)
        xi = rng.random()
        cos_theta = 1.0 - 2.0 * alpha * xi / (1.0 + alpha - xi)     # screened Rutherford
        phi = 2.0 * np.pi * rng.random()
        direction = material_fns["rotate"](direction, cos_theta, phi)

    return "stopped", position, energy


print("sample a free path -> move -> lose energy -> scatter -> repeat")

# %% [markdown]
# ## 4. The drunken walk
#
# Strip away the physics and what is left is an isotropic random walk. It is worth doing
# first because it has an exact answer: after $N$ steps of length $\ell$,
#
# $$\langle \mathbf{r} \rangle = 0, \qquad \langle r^2 \rangle = N\ell^2$$
#
# The walker goes nowhere on average, but spreads as $\sqrt{N}$. That square root is
# diffusion, and it is why a photon takes ~100,000 years to random-walk out of the Sun's
# interior despite the radius being 2 light-seconds.

# %%
walks = random_walk(4000, 400, step_length=1.0, rng=rng)
steps = np.arange(walks.shape[1])
msd = (walks ** 2).sum(axis=2).mean(axis=0)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for k in range(12):
    axes[0].plot(walks[k, :, 0], walks[k, :, 1], lw=0.7)
axes[0].plot(0, 0, "ko", ms=5)
axes[0].set(xlabel="$x$", ylabel="$y$", title="Twelve walkers, 400 steps each (projected)")
axes[0].set_aspect("equal")

axes[1].plot(steps, msd, lw=1.4, label="measured $\\langle r^2 \\rangle$")
axes[1].plot(steps, steps, "k--", lw=1, label="$N\\ell^2$")
axes[1].set(xlabel="steps $N$", ylabel="$\\langle r^2 \\rangle$", title="Diffusive spreading")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"<r^2> after 400 steps : {msd[-1]:.2f}   (exact 400)")
print(f"<r> after 400 steps   : {np.linalg.norm(walks[:, -1].mean(axis=0)):.3f}   (exact 0)")
print(f"rms displacement      : {np.sqrt(msd[-1]):.2f}   (exact 20)")

# %% [markdown]
# ## 5. Real transport: electrons into a solid
#
# Now with cross sections. Electrons enter a semi-infinite target along $+z$ and are
# followed until they stop or leave. Everything below comes from the material's $Z$, $A$,
# $\rho$ and $J$ — four numbers.

# %%
energies = np.logspace(np.log10(1.0), np.log10(100.0), 60)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for name in ("Al", "Cu", "Au"):
    z, a, rho, j = MATERIALS[name]
    axes[0].loglog(energies, [rutherford_cross_section(z, e) for e in energies], label=name)
    axes[1].loglog(energies, [mean_free_path(name, e) * 1e7 for e in energies], label=name)
    axes[2].loglog(energies, [stopping_power(name, e) * 1e-4 for e in energies], label=name)

axes[0].set(xlabel="$E$ [keV]", ylabel="$\\sigma$ [cm$^2$]", title="Elastic cross section")
axes[1].set(xlabel="$E$ [keV]", ylabel="$\\lambda$ [nm]", title="Mean free path")
axes[2].set(xlabel="$E$ [keV]", ylabel="$-\\mathrm{d}E/\\mathrm{d}s$ [keV/$\\mu$m]",
            title="Stopping power")
for ax in axes:
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"{'material':>10}{'Z':>5}{'mfp @ 20 keV':>16}{'stopping @ 20 keV':>22}")
for name in ("Al", "Cu", "Ag", "Au", "U"):
    z = MATERIALS[name][0]
    print(f"{name:>10}{z:>5}{mean_free_path(name, 20.0) * 1e7:>13.2f} nm"
          f"{stopping_power(name, 20.0) * 1e-4:>17.2f} keV/um")

# %% [markdown]
# Heavier elements scatter far more strongly ($\sigma \propto Z^2$) and stop electrons
# faster, so the mean free path at 20 keV drops by an order of magnitude from aluminium to
# gold, while the stopping power rises four-fold. An electron in gold is deflected ten times
# more often and loses energy four times faster per unit length — which is the whole reason
# heavy elements make good radiation shielding.

# %% [markdown]
# ### Trajectories, backscattering, and depth dose

# %%
results = {}
for name in ("Al", "Cu", "Au"):
    results[name] = simulate_electrons(name, 20.0, 500, rng=np.random.default_rng(7))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
track = results["Al"]["example_track"] * 1e4            # cm -> um
axes[0].plot(track[:, 0], track[:, 2], lw=0.8)
for seed in range(1, 25):
    t = simulate_electrons("Al", 20.0, 1, rng=np.random.default_rng(100 + seed))["example_track"] * 1e4
    axes[0].plot(t[:, 0], t[:, 2], lw=0.6, alpha=0.7)
axes[0].axhline(0, color="k", lw=1)
axes[0].invert_yaxis()
axes[0].set(xlabel="$x$ [$\\mu$m]", ylabel="depth $z$ [$\\mu$m]",
            title="25 electrons, 20 keV into aluminium")

for name, colour in zip(("Al", "Cu", "Au"), ("C0", "C1", "C2")):
    res = results[name]
    axes[1].plot(res["depth_cm"] * 1e4, res["dose_kev"], color=colour,
                 label=f"{name} ($\\eta$ = {res['backscatter']:.2f})")
axes[1].set(xlabel="depth [$\\mu$m]", ylabel="energy deposited per electron [keV]",
            title="Depth-dose profiles")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"{'material':>10}{'Z':>5}{'backscatter':>14}{'measured (lit.)':>18}{'CSDA range':>14}")
for name, lit in (("Al", 0.15), ("Cu", 0.30), ("Au", 0.49)):
    res = results[name]
    print(f"{name:>10}{MATERIALS[name][0]:>5}{res['backscatter']:>14.3f}{lit:>18.2f}"
          f"{res['csda_range_cm'] * 1e4:>11.2f} um")

# %% [markdown]
# The trajectories show what the physics does: electrons enter straight, get progressively
# randomised by elastic scattering, and the ones that happen to turn around early escape
# back out. The **backscatter coefficient** $\eta$ rises steeply with $Z$, which is why
# backscattered-electron imaging in a scanning electron microscope produces atomic-number
# contrast.
#
# **How well does this agree with experiment?** For aluminium, very well — 0.15 measured
# against 0.15 published. For copper and gold the model **overshoots**, by roughly 20%.
# That is not a bug in the implementation; it is the model. Single-scattering screened
# Rutherford neglects exchange effects, uses a crude screening function, and treats energy
# loss as perfectly continuous — all of which matter more as $Z$ grows. Production codes
# (PENELOPE, Geant4) use tabulated partial-wave cross sections instead.
#
# This is worth taking seriously as a general point: a transport simulation is only as good
# as its cross sections, and the Monte Carlo machinery around them is usually the part least
# likely to be wrong.

# %% [markdown]
# ## 6. Convergence
#
# The backscatter coefficient is a mean of a Bernoulli variable, so its error is
# $\sqrt{\eta(1-\eta)/N}$ — $1/\sqrt{N}$ again, with everything that implies.

# %%
counts = np.array([25, 50, 100, 200, 400, 800])
etas = np.array([simulate_electrons("Al", 20.0, int(n), rng=np.random.default_rng(1000 + i))["backscatter"]
                 for i, n in enumerate(counts)])
reference = results["Al"]["backscatter"]
binomial_err = np.sqrt(reference * (1 - reference) / counts)

fig, ax = plt.subplots()
ax.errorbar(counts, etas, yerr=binomial_err, fmt="o-", capsize=3, label="measured $\\pm$ binomial s.e.")
ax.axhline(reference, color="crimson", lw=1, label=f"500-electron value = {reference:.3f}")
ax.set(xscale="log", xlabel="electrons simulated", ylabel="$\\eta$",
       title="Backscatter coefficient, aluminium at 20 keV")
ax.legend(fontsize=8)
plt.show()

print(f"{'N':>7}{'eta':>9}{'binomial s.e.':>16}")
for n, eta, err in zip(counts, etas, binomial_err):
    print(f"{n:>7}{eta:>9.3f}{err:>16.4f}")
print(f"\nto halve the error bar you need 4x the electrons — the usual Monte Carlo tax")

# %% [markdown]
# ## 7. Failure modes
#
# ### 7a. Sampling directions wrong
#
# The classic transport bug: drawing $\theta$ uniformly instead of $\cos\theta$. It produces
# a direction distribution that is *not* isotropic, concentrated towards the poles, and the
# resulting walk is anisotropic — but every individual direction still looks like a perfectly
# reasonable unit vector.

# %%
n_dirs = 60_000
cos_theta_right = rng.uniform(-1, 1, n_dirs)
theta_wrong = rng.uniform(0, np.pi, n_dirs)
cos_theta_wrong = np.cos(theta_wrong)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
axes[0].hist(cos_theta_right, bins=60, density=True, color="C0", alpha=0.75, label="correct")
axes[0].hist(cos_theta_wrong, bins=60, density=True, color="C3", alpha=0.6, label="wrong")
axes[0].set(xlabel="$\\cos\\theta$", ylabel="density", title="Distribution of $\\cos\\theta$")
axes[0].legend(fontsize=8)

for ax, ct, title, colour in ((axes[1], cos_theta_right, "correct: uniform on the sphere", "C0"),
                              (axes[2], cos_theta_wrong, "wrong: clustered at the poles", "C3")):
    phi = rng.uniform(0, 2 * np.pi, n_dirs)
    st = np.sqrt(1 - ct**2)
    ax.plot(st * np.cos(phi), ct, ",", color=colour, alpha=0.25)
    ax.set(xlabel="$x$", ylabel="$z$", title=title)
    ax.set_aspect("equal")
    ax.grid(False)
plt.tight_layout()
plt.show()

for label, ct in (("correct", cos_theta_right), ("wrong", cos_theta_wrong)):
    print(f"{label:>8}:  <cos theta> = {ct.mean():+.4f}  (should be 0),  "
          f"<cos^2 theta> = {(ct**2).mean():.4f}  (should be 1/3 = 0.3333)")

# %% [markdown]
# Both have mean zero — the first moment is fine, which is why this bug survives casual
# testing. The second moment gives it away: $\langle\cos^2\theta\rangle$ should be exactly
# $1/3$ and the wrong sampling gives $1/2$. A walk built from it diffuses faster along $z$
# than across it, by a factor that no amount of extra sampling will fix.
#
# ### 7b. Analogue Monte Carlo on a rare event
#
# Ask for something that almost never happens — the fraction of particles penetrating deep
# into a shield — and plain simulation returns zero, with an error bar of zero.

# %%
def penetration_analogue(n_particles, depth_target, survival=0.75, rng=None):
    """Fraction of particles crossing depth_target through an absorbing slab.

    Each collision scatters isotropically and absorbs the particle with probability
    1 - survival. No weights: every particle is followed faithfully until it is absorbed,
    escapes back out the front, or gets through.
    """
    rng = np.random.default_rng() if rng is None else rng
    z = np.zeros(n_particles)
    alive = np.ones(n_particles, dtype=bool)
    for _ in range(300):
        if not alive.any():
            break
        cos_t = rng.uniform(-1, 1, n_particles)
        z = np.where(alive, z - np.log(rng.random(n_particles)) * cos_t, z)
        alive &= z > 0.0                                 # escaped back out the front
        alive &= rng.random(n_particles) < survival      # absorbed
        alive &= z < depth_target                        # got through: stop following
    return float(np.mean(z >= depth_target))


print(f"{'depth':>8}{'N = 1,000':>14}{'N = 50,000':>14}")
for depth in (5.0, 10.0, 20.0, 30.0):
    a = penetration_analogue(1_000, depth, rng=np.random.default_rng(4))
    b = penetration_analogue(50_000, depth, rng=np.random.default_rng(5))
    print(f"{depth:>8.0f}{a:>14.5f}{b:>14.6f}")

# %% [markdown]
At depth 10 a thousand particles return exactly 0.00000, while fifty thousand find the
# true answer to be around $10^{-4}$. By depth 20 even fifty thousand return zero. The
# honest error bar on "zero out of fifty thousand" is not zero — it is "somewhere below
# $10^{-5}$", which does not distinguish a safe shield from a lethal one.
#
# This is the structural weakness of analogue Monte Carlo: it spends its effort in
# proportion to how often things happen, and you are usually asking about the things that
# almost never happen. No increase in $N$ fixes it, because the cost grows as the
# reciprocal of the probability you are trying to measure. That is what variance reduction
# is for.
#
# ### 7c. Variance reduction done wrong
#
# Russian roulette is unbiased *only* if the survivors are reweighted. Forgetting the
# $1/p$ factor is a one-character omission that silently destroys particles — and the result
# looks plausible, just too small.

# %%
weights = np.full(200_000, 1.0)
threshold, survival = 1.5, 0.25          # threshold above 1 so every particle plays

correct = russian_roulette(weights, threshold, survival, rng)
biased = weights.copy()
low = biased < threshold
killed = low & (rng.random(biased.shape) > survival)
biased[killed] = 0.0                     # survivors NOT reweighted — the bug

print(f"total weight before          : {weights.sum():,.0f}")
print(f"after correct Russian roulette: {correct.sum():,.0f}   "
      f"({correct.sum() / weights.sum():.4f} of the original)")
print(f"after the buggy version       : {biased.sum():,.0f}   "
      f"({biased.sum() / weights.sum():.4f} of the original)")
print(f"\nthe bug loses {1 - biased.sum() / weights.sum():.0%} of the signal — "
      f"exactly the survival probability")

# %% [markdown]
# The correct version preserves the total weight to within sampling noise; the buggy one
# retains only the surviving fraction. Any tally computed from it is too low by a constant
# factor, which is the most dangerous kind of error because the *shape* of every
# distribution is still right.

# %% [markdown]
# ## 8. Cost and comparison
#
# | Approach | Cost | Use when |
# |---|---|---|
# | **Analogue MC** (this notebook) | $\mathcal{O}(N \times \text{collisions})$ | you want the honest answer and the event is common |
# | **Condensed history** | 10–100x fewer steps | charged particles, where single scattering is unaffordable |
# | **Variance reduction** | same cost, smaller variance | rare events: shielding, deep penetration |
# | **Deterministic** ($S_N$, $P_N$) | solve a discretised Boltzmann equation | low dimension, smooth solution, need the answer *everywhere* |
# | **Diffusion approximation** | solve one PDE (`12`) | many mean free paths, scattering dominates absorption |
#
# The last row is the connection worth holding on to. In the limit of many scattering events
# and little absorption, the transport equation *becomes* a diffusion equation — the random
# walk of §4 turning into $\partial_t \phi = D\nabla^2\phi$. So Monte Carlo transport and
# the parabolic PDEs of notebook `12` are two descriptions of the same physics at different
# scales. Monte Carlo is exact but slow and noisy; diffusion is fast and smooth but wrong
# near boundaries, near sources, and wherever absorption competes with scattering.
#
# The cost scaling is also worth being blunt about: the error is $\mathcal{O}(N^{-1/2})$ and
# each particle costs a full collision history. Doubling the accuracy of a dose calculation
# quadruples a run that may already take hours. Every technique in this notebook's §2 exists
# to attack the constant, because the exponent is not negotiable.

# %% [markdown]
# ## 9. Exercises
#
# 1. Measure how the backscatter coefficient of aluminium depends on the incident energy from
#    5 to 100 keV. It is nearly flat — why? (Think about what happens to both $\lambda$ and
#    $\mathrm{d}E/\mathrm{d}s$ as $E$ changes, and what their ratio does.)
# 2. Add an angle of incidence: start electrons at 60° to the surface normal. Backscattering
#    should rise sharply. Explain the mechanism geometrically.
# 3. Implement splitting as the complement of Russian roulette, and use both to compute the
#    deep-penetration fraction of §7b at depth 25. How many effective particles do you need
#    for three significant figures, and how does that compare with analogue simulation?
# 4. Implement a simple condensed-history scheme: replace $k$ single scatterings with one
#    step whose deflection is drawn from a Gaussian of variance $k\langle\theta^2\rangle$.
#    For what $k$ does the depth-dose profile start to differ measurably from the
#    single-scattering result?
#
# ## 10. References
#
# - Scherer, *Computational Physics*, 3rd ed. — ch. 17 (random walk and Brownian motion):
#   §17.1 Markovian discrete time models, §17.2 the random walk in one dimension,
#   §17.4 Langevin dynamics.
# - Klimo, *Počítačová fyzika 1*, lecture 5 (`refs/2025/lekce5.pptx`) — electron transport,
#   the continuous slowing down approximation, and variance-reduction techniques.
# - `refs/Literatura/Monte Carlo/Monte Carlo Methods for Particle Transport.pdf` and
#   `Neutron transport simulation.pdf` — the transport equation and its Monte Carlo solution.
# - `refs/Literatura/Monte Carlo/PENELOPE-2018_ A Code System for Monte Carlo Simulation of
#   Electron and Photon Transport.pdf` — the production-quality version of this notebook,
#   including the partial-wave cross sections that fix the high-$Z$ discrepancy in §5.
# - Reference implementations: `refs/2025/Priklady/MC transport/MCelectron.m` (the screened
#   Rutherford model and Bethe stopping power used here) and `RandomWalk3D.m`.
# - Joy & Luo, *An empirical stopping power relationship for low-energy electrons*,
#   Scanning 11 (1989) 176 — the modified Bethe formula in §2.
