# %% [markdown]
# # 09 — Metropolis, Markov chains and ergodicity
#
# **What this method is for.** Notebook `08` ended on a wall. Importance sampling needs a
# proposal density you can sample from *and* evaluate, normalised. The distribution we
# actually want in statistical physics is the Boltzmann distribution
# $p(\mathbf{x}) \propto e^{-E(\mathbf{x})/k_BT}$, and normalising it means computing the
# partition function $Z$ — a $3N$-dimensional integral that is the very thing we cannot do.
#
# Metropolis walks around the wall. Instead of drawing independent samples, build a random
# walk whose *long-run visiting frequency* is the distribution you want. The walk only ever
# compares two states, so $Z$ cancels and never has to be known. It is the single most
# important algorithm in computational statistical physics.
#
# **Read before:** `08_monte_carlo_sampling` (sampling and importance sampling),
# `02_mechanics_statphys` §7 (the Boltzmann factor), `07_md_thermostats_rdf` ($g(r)$).
# **Payoff:** §8 computes $g(r)$ for the same liquid as notebook `07`, by sampling instead
# of by integrating, and gets the same answer.

# %%
import numpy as np
import matplotlib.pyplot as plt

from cfphys.mc import (autocorrelation, ising_sweep, lj_energy, lj_energy_one,
                       lj_mc_sweep, metropolis, stationary_distribution)
from cfphys.md import cubic_lattice, radial_distribution
from cfphys.util import use_style

use_style()
rng = np.random.default_rng(99)

# %% [markdown]
# ## 2. Theory
#
# ### Markov chains and the transition matrix
#
# A **Markov process** is one with no memory: where you go next depends only on where you
# are, not how you got there. For a finite set of states that is a **transition matrix**
# $T$, with $T_{ij}$ the probability of moving from state $i$ to state $j$. Each row sums
# to one.
#
# A distribution $\boldsymbol{\pi}$ is **stationary** if running the chain leaves it
# unchanged:
#
# $$\boldsymbol{\pi} T = \boldsymbol{\pi}$$
#
# — so $\boldsymbol{\pi}$ is a left eigenvector of $T$ with eigenvalue 1.
#
# ### Ergodicity: two conditions, both necessary
#
# A stationary distribution exists and is unique, and the chain converges to it from any
# start, provided the chain is
#
# - **irreducible** — every state is reachable from every other. Otherwise the chain gets
#   trapped in a subset and the answer depends on where you started.
# - **aperiodic** — it does not cycle with a fixed period.
#
# Together these are **ergodicity**, and the practical statement is the **ergodic
# hypothesis**: a long time average along one chain equals an average over the ensemble.
# That is the licence to replace an impossible integral with a long simulation, and §8 is
# it being cashed in.
#
# ### Detailed balance
#
# We want to *construct* a chain with a prescribed $\boldsymbol{\pi}$. Rather than solve for
# $T$, impose the stronger, local condition of **detailed balance**:
#
# $$\pi_i T_{ij} = \pi_j T_{ji}$$
#
# In words: at equilibrium, traffic from $i$ to $j$ exactly balances traffic from $j$ to $i$.
# Summing over $i$ recovers stationarity, so detailed balance is sufficient (not necessary,
# but it is constructive, which is what matters).
#
# ### The Metropolis rule
#
# Split each move into a symmetric proposal and an acceptance test. Propose $j$ from $i$
# with probability $q_{ij} = q_{ji}$, then accept with
#
# $$A_{ij} = \min\left(1, \frac{\pi_j}{\pi_i}\right)$$
#
# Check detailed balance: if $\pi_j > \pi_i$ then $A_{ij} = 1$ and $A_{ji} = \pi_i/\pi_j$,
# so $\pi_i q A_{ij} = \pi_i q$ and $\pi_j q A_{ji} = \pi_j q \pi_i / \pi_j = \pi_i q$.
# Equal. It works for any $\boldsymbol{\pi}$.
#
# **Only the ratio appears.** For the Boltzmann distribution,
#
# $$\frac{\pi_j}{\pi_i} = \frac{e^{-E_j/k_BT}/Z}{e^{-E_i/k_BT}/Z} = e^{-\Delta E/k_BT}$$
#
# and $Z$ is gone. Downhill moves are always accepted; uphill moves are accepted with
# probability $e^{-\Delta E / k_BT}$. That one line is why statistical mechanics is
# computable.
#
# ### The acceptance fraction
#
# The step size is a free parameter and it matters. Too small, and every move is accepted
# but the walk barely moves. Too large, and almost every move is rejected so the walk barely
# moves. Both extremes explore slowly; the optimum is in between, conventionally quoted as
# an acceptance fraction near **0.2–0.5** (0.234 is the asymptotically optimal value for
# random-walk Metropolis in high dimensions). §6 measures it.

# %% [markdown]
# ## 3. The core algorithm
#
# From `cfphys/mc/metropolis.py`. The whole method is the three lines around the
# `np.log(rng.random()) < ...` test.

# %%
def metropolis_inline(log_target, x0, n, step, rng, burn_in=0):
    """Random-walk Metropolis. log_target may be unnormalised — only differences are used."""
    x = np.asarray(x0, dtype=float)
    logp = log_target(x)
    out = np.empty((n,) + x.shape)
    accepted = 0
    for i in range(n + burn_in):
        trial = x + rng.normal(0.0, step, size=x.shape)
        logp_trial = log_target(trial)
        if np.log(rng.random()) < logp_trial - logp:        # always true if uphill
            x, logp = trial, logp_trial
            accepted += 1
        if i >= burn_in:
            out[i - burn_in] = x
    return out, accepted / (n + burn_in)


def lj_mc_sweep_inline(pos, box, beta, max_dr, rng):
    """One sweep = N attempted single-particle moves, each costing O(N), not O(N^2)."""
    accepted = 0
    for i in rng.permutation(len(pos)):
        old = pos[i]
        trial = (old + rng.uniform(-max_dr, max_dr, size=pos.shape[1])) % box
        delta = lj_energy_one(pos, i, trial, box) - lj_energy_one(pos, i, old, box)
        if delta <= 0.0 or rng.random() < np.exp(-beta * delta):   # the Metropolis rule
            pos[i] = trial
            accepted += 1
    return pos, accepted / len(pos)


print("metropolis and the Lennard-Jones sweep")

# %% [markdown]
# ## 4. Minimal example: sampling without a normalisation
#
# A bimodal target, written down deliberately **unnormalised** — we never compute its
# integral, and never need to.

# %%
def log_target(x):
    """log of an unnormalised bimodal density."""
    return np.log(np.exp(-((x - 1.2) ** 2) / 0.08)
                  + 0.6 * np.exp(-((x - 2.6) ** 2) / 0.18) + 1e-300)


chain, acceptance = metropolis(log_target, np.array(1.0), 200_000, step=0.6,
                               rng=rng, burn_in=5_000)

grid = np.linspace(-0.5, 4.5, 500)
density = np.exp(log_target(grid))
density /= np.trapezoid(density, grid)          # normalise only for the plot

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].plot(chain[:1500], lw=0.6)
axes[0].set(xlabel="step", ylabel="$x$", title="The chain wanders between the two modes")

axes[1].hist(chain.ravel(), bins=90, range=(-0.5, 4.5), density=True, color="0.75")
axes[1].plot(grid, density, "crimson", lw=1.8, label="target (normalised for display)")
axes[1].set(xlabel="$x$", ylabel="density", title="Visiting frequency = the target")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"acceptance fraction : {acceptance:.3f}")
print(f"chain mean          : {chain.mean():.4f}")
print(f"exact mean          : {np.trapezoid(grid * density, grid):.4f}")

# %% [markdown]
# ## 5. Behaviour
#
# ### A transition matrix and its stationary distribution
#
# Three states, a made-up transition matrix. Two ways to find where the chain spends its
# time: raise $T$ to a high power, or take the eigenvector. They agree, and so does actually
# running the chain.

# %%
T = np.array([[0.70, 0.20, 0.10],
              [0.15, 0.60, 0.25],
              [0.20, 0.30, 0.50]])

pi_eig = stationary_distribution(T)
pi_power = np.linalg.matrix_power(T, 500)[0]

state, visits = 0, np.zeros(3)
for _ in range(300_000):
    state = rng.choice(3, p=T[state])
    visits[state] += 1
pi_empirical = visits / visits.sum()

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
width = 0.26
idx = np.arange(3)
for offset, (vals, label) in zip((-width, 0, width),
                                 ((pi_eig, "eigenvector"), (pi_power, "$T^{500}$"),
                                  (pi_empirical, "simulated"))):
    axes[0].bar(idx + offset, vals, width, label=label)
axes[0].set(xticks=idx, xticklabels=["A", "B", "C"], ylabel="$\\pi$",
            title="Three routes to the same stationary distribution")
axes[0].legend(fontsize=8)

distances = [np.abs(np.linalg.matrix_power(T, k)[0] - pi_eig).sum() for k in range(1, 40)]
axes[1].semilogy(range(1, 40), distances)
axes[1].set(xlabel="steps $k$", ylabel="$\\|T^k_{0\\cdot} - \\pi\\|_1$",
            title="Forgetting the start, geometrically")
plt.tight_layout()
plt.show()

print(f"eigenvector : {np.round(pi_eig, 5)}")
print(f"T^500       : {np.round(pi_power, 5)}")
print(f"simulated   : {np.round(pi_empirical, 5)}")
print(f"\nsecond eigenvalue |lambda_2| = {sorted(np.abs(np.linalg.eigvals(T)))[-2]:.4f}"
      f"  -> relaxation time {-1 / np.log(sorted(np.abs(np.linalg.eigvals(T)))[-2]):.2f} steps")

# %% [markdown]
# The rate of forgetting is set by the **second** eigenvalue. $\lambda_1 = 1$ is the
# stationary state; $|\lambda_2|$ controls how fast everything else decays. A chain with
# $|\lambda_2|$ close to 1 is slow to equilibrate — and for the physical systems below,
# that is exactly what happens near a phase transition.
#
# ### The Ising model
#
# The simplest system with a genuine phase transition. Spins $s_i = \pm 1$ on a square
# lattice, energy $E = -\sum_{\langle ij \rangle} s_i s_j$. Below a critical temperature the
# spins align spontaneously; above it they do not. Onsager solved it exactly in 1944:
#
# $$T_c = \frac{2}{\ln(1 + \sqrt{2})} \approx 2.269$$

# %%
def ising_run(size, temp, sweeps=800, burn=300, seed=0):
    local = np.random.default_rng(seed)
    spins = local.choice([-1, 1], size=(size, size)).astype(np.int64)
    mags, energies, accs = [], [], []
    for sweep in range(sweeps):
        spins, acc = ising_sweep(spins, 1.0 / temp, local)
        if sweep >= burn:
            mags.append(abs(spins.mean()))
            energies.append(-np.sum(spins * (np.roll(spins, 1, 0) + np.roll(spins, 1, 1))) / spins.size)
            accs.append(acc)
    return np.mean(mags), np.mean(energies), np.var(mags) * spins.size / temp**2, np.mean(accs)


temps = np.linspace(1.4, 3.4, 24)
results = np.array([ising_run(16, t, seed=int(100 + i)) for i, t in enumerate(temps)])
t_c = 2.0 / np.log(1 + np.sqrt(2))

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for ax, col, label in zip(axes, (0, 1, 2),
                          ("$\\langle |m| \\rangle$", "energy per spin", "susceptibility")):
    ax.plot(temps, results[:, col], "o-", ms=4)
    ax.axvline(t_c, color="crimson", ls="--", lw=1)
    ax.set(xlabel="$T$", ylabel=label)
axes[0].text(t_c + 0.05, 0.85, "$T_c$", color="crimson")
axes[0].set_title("Order parameter")
axes[1].set_title("Energy")
axes[2].set_title("Fluctuations peak at $T_c$")
plt.tight_layout()
plt.show()

print(f"Onsager T_c                     : {t_c:.4f}")
print(f"T of peak susceptibility (16x16): {temps[np.argmax(results[:, 2])]:.4f}")
print(f"acceptance fraction, T = 1.4    : {results[0, 3]:.3f}")
print(f"acceptance fraction, T = 3.4    : {results[-1, 3]:.3f}")

# %% [markdown]
# The magnetisation falls from 1 to 0, the energy has an inflection, and the susceptibility
# peaks — all near $T_c$. The peak is slightly displaced from Onsager's value because a
# $16 \times 16$ lattice is not infinite; locating $T_c$ properly needs finite-size scaling
# across several lattice sizes.

# %% [markdown]
# ## 6. Convergence: tuning the step size
#
# The acceptance fraction is not something to maximise. What matters is how fast the chain
# decorrelates, and that is worst at **both** extremes.

# %%
steps = np.array([0.02, 0.05, 0.1, 0.3, 0.6, 1.2, 2.5, 5.0, 10.0])
rows = []
for step in steps:
    chain_s, acc_s = metropolis(log_target, np.array(1.0), 40_000, step=step,
                                rng=np.random.default_rng(4), burn_in=2_000)
    acf = autocorrelation(chain_s.ravel(), max_lag=400)
    tau = 1.0 + 2.0 * np.sum(acf[1:][acf[1:] > 0.02])        # integrated autocorrelation time
    rows.append((step, acc_s, tau, chain_s.mean()))

rows = np.array(rows)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].semilogx(rows[:, 0], rows[:, 1], "o-")
axes[0].axhspan(0.2, 0.5, color="C2", alpha=0.15, label="conventional target 0.2–0.5")
axes[0].set(xlabel="proposal step", ylabel="acceptance fraction", title="Acceptance falls with step size")
axes[0].legend(fontsize=8)

axes[1].loglog(rows[:, 0], rows[:, 2], "o-")
axes[1].set(xlabel="proposal step", ylabel="autocorrelation time $\\tau$",
            title="Cost per independent sample has a minimum")
plt.tight_layout()
plt.show()

print(f"{'step':>7}{'acceptance':>13}{'tau':>9}{'mean':>10}")
for step, acc_s, tau, mean_s in rows:
    print(f"{step:>7.2f}{acc_s:>13.3f}{tau:>9.1f}{mean_s:>10.4f}")
best = rows[np.argmin(rows[:, 2])]
print(f"\nfastest mixing at step {best[0]}, acceptance {best[1]:.2f}, tau {best[2]:.1f}")

# %% [markdown]
# $\tau$ is the number of chain steps between effectively independent samples, so the useful
# sample count is $N/\tau$, not $N$. The minimum sits at a step of about 1.2, where the
# acceptance fraction is a few tenths — which is where the rule of thumb comes from.
#
# Look at the smallest steps, though. At step 0.02 the reported mean is 1.24 against a true
# 1.86, and at 0.05 the measured $\tau$ is *larger* than at 0.02. Neither number should be
# believed: those chains never crossed between the two modes within 40,000 steps, so they
# sampled one mode and the autocorrelation estimate ran out of series before it ran out of
# correlation. A too-small step does not merely make the chain slow — it makes it
# effectively non-ergodic, which §7a is about.

# %% [markdown]
# ## 7. Failure modes
#
# ### 7a. A chain that cannot reach everywhere
#
# Irreducibility is not decoration. With a target that has two well-separated modes and a
# proposal too small to jump between them, the chain samples one mode perfectly and reports
# a confident, wrong answer.

# %%
def log_bimodal_far(x):
    """Two narrow modes a long way apart."""
    return np.log(np.exp(-((x + 4.0) ** 2) / 0.1) + np.exp(-((x - 4.0) ** 2) / 0.1) + 1e-300)


fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, step, title in ((axes[0], 0.35, "step 0.35: trapped"), (axes[1], 6.0, "step 6.0: ergodic")):
    chain_f, acc_f = metropolis(log_bimodal_far, np.array(-4.0), 120_000, step=step,
                                rng=np.random.default_rng(8), burn_in=2_000)
    ax.hist(chain_f.ravel(), bins=100, range=(-6, 6), density=True, color="0.75")
    ax.set(xlabel="$x$", ylabel="density", title=f"{title}  (acc {acc_f:.2f})")
    frac = float(np.mean(chain_f > 0))
    ax.text(0.03, 0.9, f"fraction in right mode: {frac:.3f}\n(true value 0.500)",
            transform=ax.transAxes, fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="0.7"))
plt.tight_layout()
plt.show()

for step in (0.35, 1.0, 3.0, 6.0):
    chain_f, acc_f = metropolis(log_bimodal_far, np.array(-4.0), 120_000, step=step,
                                rng=np.random.default_rng(8), burn_in=2_000)
    print(f"step {step:>4.2f}:  acceptance {acc_f:.3f},  fraction in right mode "
          f"{float(np.mean(chain_f > 0)):.4f}   (should be 0.5)")

# %% [markdown]
# At step 0.35 the acceptance fraction is a healthy 0.6 — right in the recommended band —
# and the answer is completely wrong. **The acceptance fraction is not a diagnostic for
# ergodicity.** Nothing in the output of a trapped chain looks wrong; you have to know the
# physics well enough to suspect it. This is exactly the problem that parallel tempering,
# umbrella sampling and cluster algorithms exist to solve, and it is why the Ising model near
# $T_c$ (where domains become large) is hard for single-spin-flip Metropolis.
#
# ### 7b. Forgetting the burn-in
#
# The chain starts wherever you put it, which is generally not a typical state.

# %%
start_far = np.array(12.0)
chain_b, _ = metropolis(log_target, start_far, 60_000, step=1.2,
                        rng=np.random.default_rng(12), burn_in=0)

fig, ax = plt.subplots()
ax.plot(chain_b.ravel()[:4_000], lw=0.7)
ax.axvspan(0, 400, color="C3", alpha=0.2, label="burn-in: not from the target")
ax.set(xlabel="step", ylabel="$x$", title="Starting far from anywhere the target lives")
ax.legend(fontsize=8)
plt.show()

exact_mean = float(np.trapezoid(grid * density, grid))
print(f"exact mean                        : {exact_mean:.4f}")
print(f"mean over all 60,000 steps        : {chain_b.mean():.4f}")
print(f"mean discarding the first 400     : {chain_b[400:].mean():.4f}")
print(f"\nshort run, 2,000 steps, no discard : {chain_b[:2000].mean():.4f}")
print(f"short run, 2,000 steps, discarded  : {chain_b[400:2000].mean():.4f}")

# %% [markdown]
# Discarding the burn-in removes the bias, but notice the last two lines: on a short chain
# it helps and still is not enough, because 1,600 correlated samples is simply too few.
# Burn-in and run length are separate problems and fixing one does not fix the other.
#
# This is the third time the same mistake has appeared — `05` §7b biased a Lyapunov
# exponent, `07` §7c biased a $g(r)$, and here it biases a mean. Transients are not a
# special case; discarding them is part of the method.

# %% [markdown]
# ## 8. The payoff: Monte Carlo and molecular dynamics agree
#
# Notebook `07` computed $g(r)$ for a Lennard-Jones liquid by integrating Newton's equations
# with a thermostat. Here is the same state point — $\rho = 0.8$, $T = 1.2$ — sampled by
# Metropolis Monte Carlo. No forces, no velocities, no time: just proposed displacements
# accepted or rejected on $e^{-\Delta E / k_BT}$.
#
# If the ergodic hypothesis holds, the two must give the same answer.

# %%
density_mc, temp_mc = 0.8, 1.2
pos, box = cubic_lattice(5, density_mc)
beta = 1.0 / temp_mc

frames, accs = [], []
for sweep in range(1400):
    pos, acc = lj_mc_sweep(pos, box, beta, max_dr=0.12, rng=rng)
    accs.append(acc)
    if sweep >= 400 and sweep % 10 == 0:
        frames.append(pos.copy())

r_mc, g_mc = radial_distribution(frames, box)
print(f"N = {len(pos)}, sweeps = 1400, frames kept = {len(frames)}")
print(f"acceptance fraction after equilibration: {np.mean(accs[400:]):.3f}")
print(f"energy per particle: {lj_energy(pos, box) / len(pos):.4f}")

# %%
from cfphys.md import andersen, lj_forces, maxwell_velocities, remove_drift, run

pos_md, box_md = cubic_lattice(5, density_mc)
vel_md = remove_drift(maxwell_velocities(len(pos_md), temp_mc, rng=rng))
md_frames = []
run(pos_md, vel_md, 0.004, 16_000, lambda p: lj_forces(p, box_md), sample_every=50,
    callback=lambda s, p, v: md_frames.append(p.copy()) if s >= 4_000 else None,
    thermostat=andersen(temp_mc, 1.0, rng=rng))
r_md, g_md = radial_distribution(md_frames, box_md)

fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(r_md, g_md, lw=2.4, color="C0", alpha=0.6, label=f"MD + thermostat ({len(md_frames)} frames)")
ax.plot(r_mc, g_mc, lw=1.3, color="C3", label=f"Metropolis MC ({len(frames)} frames)")
ax.axhline(1.0, color="k", ls=":", lw=0.7)
ax.set(xlabel="$r$", ylabel="$g(r)$", xlim=(0.8, 0.5 * box),
       title=f"Same liquid, two unrelated methods ($\\rho$ = {density_mc}, $T$ = {temp_mc})")
ax.legend(fontsize=8)
plt.show()

window = (r_mc > 0.9) & (r_mc < 2.5)
print(f"MC first peak : {g_mc.max():.3f} at r = {r_mc[np.argmax(g_mc)]:.3f}")
print(f"MD first peak : {g_md.max():.3f} at r = {r_md[np.argmax(g_md)]:.3f}")
print(f"max |g_MC - g_MD| over 0.9 < r < 2.5 : {np.abs(g_mc - g_md)[window].max():.3f}")
print(f"rms difference                        : {np.sqrt(np.mean((g_mc - g_md)[window]**2)):.3f}")

# %% [markdown]
# The curves lie on top of each other. The residual difference is statistical noise — the MC
# run has a third as many frames — not a systematic disagreement.
#
# This is worth pausing on. One calculation followed Newton's laws through time; the other
# made random displacements with no dynamics, no momentum and no notion of time at all. They
# produce the same structure because both sample the same canonical distribution, and the
# ergodic hypothesis says a time average along one trajectory equals an average over the
# ensemble. It is an assumption, it is not provable for a realistic system, and here it is
# being checked.
#
# ### Which to use
#
# | | Molecular dynamics | Metropolis Monte Carlo |
# |---|---|---|
# | Cost per update | $\mathcal{O}(N^2)$ for all forces | $\mathcal{O}(N)$ per single-particle move |
# | Natural ensemble | NVE; NVT needs a thermostat | whichever you write into the acceptance rule |
# | Gives you time? | **yes** — diffusion, viscosity, correlations | no |
# | Moves available | only what physics allows | anything, including unphysical shortcuts |
# | Struggles with | long timescales, rare events | ergodicity when modes are separated (§7a) |
#
# The decisive question is whether you need dynamics. If you do, it is MD. If you only want
# static equilibrium averages, Monte Carlo is usually cheaper and can make moves no physical
# trajectory ever would — swapping two particles' identities, changing the volume, inserting
# a particle from nowhere. That freedom is what makes it so effective for phase equilibria.

# %% [markdown]
# ## 9. Exercises
#
# 1. The Ising peak in §5 is displaced from Onsager's $T_c$. Run $L = 8, 16, 32$ and locate
#    the susceptibility peak for each. Fit $T_c(L) = T_c(\infty) + aL^{-1/\nu}$ with
#    $\nu = 1$ and see how close you get to 2.269.
# 2. Verify detailed balance numerically: for the three-state chain of §5, construct the
#    Metropolis transition matrix for some target $\boldsymbol{\pi}$ and check
#    $\pi_i T_{ij} = \pi_j T_{ji}$ for every pair.
# 3. Implement the Wolff cluster algorithm for the Ising model: flip whole correlated
#    clusters rather than single spins. Compare autocorrelation times at $T_c$ — the
#    improvement near criticality should be dramatic. Why does it help exactly where
#    single-spin-flip struggles?
# 4. Add volume moves to the Lennard-Jones simulation to sample the NPT ensemble (the
#    acceptance rule gains a $PV$ term and an $N\ln(V'/V)$ term). Measure the density as a
#    function of pressure at $T = 1.2$ and locate the liquid-gas coexistence.
#
# ## 10. References
#
# - Scherer, *Computational Physics*, 3rd ed. — §9.3.7 (the Metropolis algorithm),
#   §16.2 (Monte Carlo simulation), §16.2.1 the one-dimensional Ising model,
#   §16.2.2 the two-dimensional Ising model.
# - Stickler & Schachinger, *Basic Concepts in Computational Physics*, 2nd ed. — the
#   Markov-chain and Metropolis chapters.
# - Klimo, *Počítačová fyzika 1*, lecture 3 (`refs/2025/lekce3.pptx`) — Monte Carlo in
#   statistical physics; lecture 4 (`lekce4.pptx`) — the NVT Lennard-Jones simulation.
# - Reference implementations: `refs/2025/Priklady/Metropolis/` (`LJ_NVT.m`, `LJ_Energy.m`,
#   `LJ_EnergyChange.m`, `radialDistribution.m`) and `refs/2025/Priklady/Ising/`
#   (`ising2.m`, `MonteCarlo.m`), which `lj_mc_sweep` and `ising_sweep` follow.
# - Metropolis, Rosenbluth, Rosenbluth, Teller & Teller, *Equation of state calculations by
#   fast computing machines*, J. Chem. Phys. 21 (1953) 1087 — the original.
# - Onsager, *Crystal statistics I*, Phys. Rev. 65 (1944) 117 — the exact $T_c$.
