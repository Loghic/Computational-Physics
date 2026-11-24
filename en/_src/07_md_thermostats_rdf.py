# %% [markdown]
# # 07 — Molecular dynamics II: thermostats and structure
#
# **What this method is for.** Notebook `06` built an MD code that conserves energy — the
# microcanonical (NVE) ensemble. Real experiments are not like that: they sit at a
# temperature, exchanging energy with their surroundings. This notebook does two things.
# It adds a **thermostat**, so the simulation samples the canonical (NVT) ensemble at a
# temperature you choose. And it extracts the **radial distribution function** $g(r)$, which
# is how you find out what the material actually *is* — gas, liquid or solid — from nothing
# but the coordinates.
#
# Those two halves belong together because $g(r)$ is an equilibrium average, and an
# equilibrium average is only meaningful once you have specified which ensemble you are
# averaging over.
#
# **Read before:** `06_md_potentials_verlet` (the whole machinery),
# `02_mechanics_statphys` §4, §6 (temperature, NVE vs NVT).
# **Next:** `09_metropolis_markov` computes the same $g(r)$ by sampling instead of
# integrating — and gets the same answer.

# %%
import numpy as np
import matplotlib.pyplot as plt

from cfphys.md import (andersen, berendsen, coordination_number, cubic_lattice, lj_forces,
                       maxwell_velocities, pair_distances, radial_distribution, remove_drift,
                       rescale, run, temperature)
from cfphys.util import use_style

use_style()
rng = np.random.default_rng(7)

# %% [markdown]
# ## 2. Theory
#
# ### Why plain MD cannot give you a temperature
#
# Newton's equations conserve energy. Hand them an initial state and the total energy is
# fixed forever; the temperature is then whatever equipartition says it is, and it drifts as
# energy sloshes between kinetic and potential. In `06` §5 the system was initialised at
# $T = 1.4$ and settled at $T \approx 1.16$ once the lattice melted. You cannot *ask* for a
# temperature — you can only discover one.
#
# A thermostat changes the equations of motion so that the system exchanges energy with an
# imaginary bath, and the stationary distribution becomes the canonical one:
#
# $$P(\mathbf{r}, \mathbf{v}) \propto \exp\left(-\frac{E(\mathbf{r}, \mathbf{v})}{k_B T}\right)$$
#
# ### Three thermostats, and which are lies
#
# | Thermostat | Mechanism | Samples NVT? |
# |---|---|---|
# | **Velocity rescaling** | multiply all $\mathbf{v}$ so $T$ is exactly the target | **no** |
# | **Berendsen** | same, but relaxed over a time constant $\tau$ | **no** |
# | **Andersen** | randomly replace individual velocities from Maxwell-Boltzmann | **yes** |
# | **Nosé-Hoover** | extend the Hamiltonian with a friction variable | yes (usually) |
#
# The first two are not merely approximate — they are *structurally* wrong, and in a way
# worth understanding. The canonical ensemble says that a system at temperature $T$ has a
# fluctuating kinetic energy, with
#
# $$\frac{\sigma_T}{\langle T \rangle} = \sqrt{\frac{2}{3N}}$$
#
# Hard rescaling sets $\sigma_T = 0$ exactly. It produces the right *mean* and the wrong
# *distribution*. Since fluctuations are thermodynamic response functions
# (`02` §4 extracted a heat capacity from them), a thermostat that destroys fluctuations
# destroys the physics you were probably trying to measure. §7 shows this directly.
#
# Andersen's thermostat works because it is not a modification of the dynamics at all: it is
# a Monte Carlo move interleaved with the dynamics. Each particle, with probability
# $\nu\,\Delta t$ per step, is given a fresh velocity drawn from Maxwell-Boltzmann at $T$ —
# physically, it was struck by a bath molecule. The resulting Markov chain has the canonical
# distribution as its stationary distribution, exactly. Its cost is that it randomises
# momenta, so any transport coefficient (diffusion, viscosity) measured under it is wrong.
#
# ### The radial distribution function
#
# $g(r)$ answers: *given a particle, how many more particles are at distance $r$ than there
# would be if the material were an ideal gas at the same density?*
#
# $$g(r) = \frac{\langle n(r) \rangle}{4\pi r^2 \,\Delta r\, \rho}$$
#
# The denominator is the ideal-gas expectation — the volume of a spherical shell times the
# number density. Dividing by it is what makes $g(r)$ a statement about *structure* rather
# than about how much stuff there is.
#
# Reading $g(r)$:
#
# | Feature | Means |
# |---|---|
# | $g(r) = 0$ at small $r$ | the excluded volume — particles cannot overlap |
# | a sharp first peak near $2^{1/6}\sigma$ | the first coordination shell |
# | oscillations decaying to 1 | a **liquid**: local order, no long-range order |
# | sharp peaks persisting to large $r$ | a **solid**: long-range order |
# | $g(r) \approx 1$ everywhere beyond the core | a **gas** |
# | $g(r) \to 1$ as $r \to \infty$ | always — this is a check on your normalisation |
#
# That last line is the free correctness test. If your $g(r)$ does not tend to 1, your
# normalisation is wrong, and nothing else you compute from it will be right.
#
# $g(r)$ matters beyond classification: it is measurable. X-ray and neutron scattering give
# the structure factor $S(k)$, and $S(k)$ is the Fourier transform of $g(r)$. This is the
# point where a simulation touches an experiment.

# %% [markdown]
# ## 3. The core algorithms
#
# Both are short. From `cfphys/md/thermostat.py` and `cfphys/md/rdf.py`:

# %%
def andersen_inline(t_target, nu, rng):
    """Each particle has probability nu*dt per step of being hit by the bath."""
    def apply(vel, dt):
        hit = rng.random(len(vel)) < nu * dt
        if hit.any():
            vel = vel.copy()
            vel[hit] = rng.normal(0.0, np.sqrt(t_target), size=(int(hit.sum()), vel.shape[1]))
        return vel
    return apply


def radial_distribution_inline(frames, box, n_bins=200):
    """g(r) over a set of configurations, normalised against the ideal gas."""
    n_part = len(frames[0])
    r_max = 0.5 * box                      # minimum image is only valid below box/2
    edges = np.linspace(0.0, r_max, n_bins + 1)

    counts = np.zeros(n_bins)
    for pos in frames:
        r = pair_distances(pos, box)       # every unique pair, minimum image applied
        counts += np.histogram(r[r < r_max], bins=edges)[0]

    rho = n_part / box**3
    shell = 4.0 / 3.0 * np.pi * (edges[1:]**3 - edges[:-1]**3)
    ideal = 0.5 * n_part * rho * shell * len(frames)     # 0.5: pairs counted once
    return 0.5 * (edges[1:] + edges[:-1]), counts / ideal


print("thermostat and g(r) defined")

# %% [markdown]
# ## 4. Minimal example: a thermostatted liquid
#
# 216 particles at $\rho = 0.8$, held at $T = 1.2$ by an Andersen thermostat, with
# configurations collected along the way.

# %%
def simulate(density, t_target, n_side=6, steps=12000, nu=1.0, dt=0.004,
             equilibrate=4000, seed=0, thermostat_kind="andersen"):
    """Run thermostatted MD and return (box, frames, temperatures)."""
    local_rng = np.random.default_rng(seed)
    pos, box = cubic_lattice(n_side, density)
    vel = remove_drift(maxwell_velocities(len(pos), t_target, rng=local_rng))
    force_fn = lambda p: lj_forces(p, box)

    thermo = {"andersen": andersen(t_target, nu, rng=local_rng),
              "berendsen": berendsen(t_target, tau=0.1),
              "rescale": (lambda v, dt_: rescale(v, t_target)),
              "none": None}[thermostat_kind]

    frames, temps = [], []

    def collect(step, p, v):
        if step >= equilibrate:
            frames.append(p.copy())
            temps.append(temperature(v))

    pos, vel, _ = run(pos, vel, dt, steps, force_fn, sample_every=50,
                      callback=collect, thermostat=thermo)
    return box, frames, np.array(temps)


box, frames, temps = simulate(0.8, 1.2, seed=1)
r, g = radial_distribution(frames, box)

print(f"N = {len(frames[0])}, box = {box:.3f}, frames kept = {len(frames)}")
print(f"target temperature  : 1.200")
print(f"measured mean       : {temps.mean():.4f}  +/- {temps.std():.4f}")
print(f"\ng(r) tail (r > 2.5) : {g[r > 2.5].mean():.4f}   <- must be ~1, or the normalisation is wrong")

# %% [markdown]
# The thermostat holds the mean at the value we asked for, and the $g(r)$ tail sits on 1
# without being told to. Both of those are checks, not results.

# %% [markdown]
# ## 5. Behaviour: three phases, one function
#
# The same code at three state points. Nothing changes but density and temperature.

# %%
states = [(0.05, 1.5, "gas"), (0.80, 1.2, "liquid"), (1.15, 0.45, "solid (dense, cold)")]

fig, ax = plt.subplots(figsize=(9, 4.5))
summary = []
for (dens, t_target, label), colour in zip(states, ("C0", "C1", "C2")):
    box_s, frames_s, temps_s = simulate(dens, t_target, seed=3)
    r_s, g_s = radial_distribution(frames_s, box_s)
    ax.plot(r_s, g_s, color=colour, label=f"{label}:  $\\rho$ = {dens}, $T$ = {t_target}")
    first_peak = r_s[np.argmax(g_s)]
    n_neighbours = coordination_number(r_s, g_s, dens, 1.55)
    summary.append((label, dens, g_s.max(), first_peak, n_neighbours, g_s[r_s > 0.4 * box_s].mean()))

ax.axhline(1.0, color="k", lw=0.7, ls=":")
ax.axvline(2 ** (1 / 6), color="grey", lw=0.8, ls="--")
ax.text(2 ** (1 / 6) + 0.04, 3.4, "$2^{1/6}\\sigma$", fontsize=8, color="grey")
ax.set(xlabel="$r$", ylabel="$g(r)$", xlim=(0, 4.5), title="Gas, liquid and solid tell themselves apart")
ax.legend(fontsize=8)
plt.show()

print(f"{'phase':<22}{'rho':>6}{'peak g':>9}{'at r':>7}{'neighbours':>12}{'tail':>7}")
for label, dens, peak, at_r, n_nb, tail in summary:
    print(f"{label:<22}{dens:>6.2f}{peak:>9.2f}{at_r:>7.2f}{n_nb:>12.1f}{tail:>7.3f}")

# %% [markdown]
# Everything in that table is physics read straight off the coordinates:
#
# - The **gas** is almost structureless — $g \approx 1$ beyond the excluded core, because
#   at $\rho = 0.05$ particles rarely meet.
# - The **liquid** has a strong first shell near $2^{1/6}\sigma$ (the pair-potential
#   minimum), a weaker second shell, and then nothing. Local order, no long-range order —
#   that *is* the definition of a liquid.
# - The **solid** has sharp, persistent peaks: the lattice structure survives to the edge of
#   the box.
#
# The coordination number — the integral $4\pi\rho\int_0^{r_c} r^2 g(r)\,\mathrm{d}r$ out to
# $r_c = 1.55$ — counts near neighbours: under one for the dilute gas, about twelve for the
# liquid, and close to fifteen for the solid. Twelve is the close-packed number, and that a
# *liquid* sits near it is the real point: liquids keep essentially the same local packing as
# the solid they melted from, and give up only the long-range order. The solid's count is
# higher here because at $\rho = 1.15$ the lattice is compressed enough that this cutoff
# reaches into the second shell.

# %% [markdown]
# ## 6. Convergence: how much sampling is enough?
#
# $g(r)$ is an average, so it converges like one — the noise falls as $1/\sqrt{\text{frames}}$.
# The cheapest way to see whether you have sampled enough is to watch a quantity you know
# the answer to: the tail, which must be 1.

# %%
box_c, frames_c, _ = simulate(0.8, 1.2, steps=20000, seed=11)

counts = [2, 5, 20, 80, len(frames_c)]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for n_frames in counts:
    r_c, g_c = radial_distribution(frames_c[:n_frames], box_c)
    axes[0].plot(r_c, g_c, lw=1.0, label=f"{n_frames} frames")
axes[0].axhline(1.0, color="k", ls=":", lw=0.8)
axes[0].set(xlabel="$r$", ylabel="$g(r)$", xlim=(0.8, 3.2), ylim=(0, 3.2),
            title="More frames, less noise")
axes[0].legend(fontsize=8)

reference = radial_distribution(frames_c, box_c)[1]
ns = np.array([2, 4, 8, 16, 32, 64, 128])
errs = np.array([np.abs(radial_distribution(frames_c[:n], box_c)[1] - reference).mean()
                 for n in ns])
axes[1].loglog(ns, errs, "o-", label="measured")
axes[1].loglog(ns, errs[0] * np.sqrt(ns[0] / ns), "k--", lw=1,
               label="$1/\\sqrt{\\mathrm{frames}}$")
axes[1].set(xlabel="frames averaged", ylabel="mean $|g - g_{\\mathrm{ref}}|$",
            title="Statistical convergence")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

for n_frames in counts:
    r_c, g_c = radial_distribution(frames_c[:n_frames], box_c)
    print(f"{n_frames:>5} frames:  tail = {g_c[r_c > 2.5].mean():.4f}")

# %% [markdown]
# The error falls as $1/\sqrt{N_{\text{frames}}}$, exactly as for any Monte Carlo average —
# which is a warning as much as a reassurance. Halving the noise costs four times the
# simulation. There is no way around it except reducing the variance per frame, which is
# what importance sampling (`08`) and better estimators are for.
#
# A subtlety: successive frames are **correlated**, so they are not independent samples and
# the effective count is smaller than the nominal one. Sampling every 50 steps, as here,
# rather than every step, is an attempt to decorrelate; doing it properly means measuring
# the autocorrelation time.

# %% [markdown]
# ## 7. Failure modes
#
# ### 7a. A thermostat that gets the mean right and the physics wrong
#
# Compare the distribution of instantaneous temperature under three thermostats against what
# the canonical ensemble demands.

# %%
n_part = 216
expected = 1.2 * np.sqrt(2 / (3 * n_part))          # canonical width
span = (1.2 - 5 * expected, 1.2 + 5 * expected)     # a common range, so they are comparable

fig, ax = plt.subplots()
rows = []
for kind, colour in (("rescale", "C3"), ("berendsen", "C1"), ("andersen", "C0")):
    _, _, temps_k = simulate(0.8, 1.2, steps=20000, seed=5, thermostat_kind=kind)
    ax.hist(temps_k, bins=40, range=span, density=True, alpha=0.5, color=colour, label=kind)
    rows.append((kind, temps_k.mean(), temps_k.std()))

ax.axvline(1.2, color="k", lw=1, ls=":")
ax.set(xlabel="instantaneous temperature", ylabel="density",
       title="All three hit the target mean; only one has the right spread")
ax.legend(fontsize=8)
plt.show()

print(f"{'thermostat':<12}{'mean T':>10}{'std T':>10}{'canonical std':>16}")
for kind, mean_t, std_t in rows:
    print(f"{kind:<12}{mean_t:>10.4f}{std_t:>10.5f}{expected:>16.5f}")
print(f"\ncanonical prediction: T * sqrt(2/3N) = {expected:.5f}")

# %% [markdown]
# Hard rescaling produces a *delta function*: the temperature is exactly 1.2 at every single
# step, with zero spread. Berendsen is better but still far too narrow. Only Andersen
# reproduces the canonical width.
#
# If you had used rescaling and then tried to extract a heat capacity from the fluctuations,
# as `02` §4 did, you would have got infinity. The mean was right the whole time.
#
# ### 7b. Computing $g(r)$ beyond half the box
#
# The minimum image convention replaces each particle by its nearest periodic copy. Beyond
# $r = L/2$ that is not a well-defined notion — a particle would be inside the cutoff sphere
# of two different images of the same neighbour — so the histogram stops counting what you
# think it counts.

# %%
def rdf_overreach(frames, box, n_bins=200, r_max_factor=0.87):
    """Deliberately broken: histogram out to r_max_factor * box instead of box / 2."""
    n_part = len(frames[0])
    edges = np.linspace(0.0, r_max_factor * box, n_bins + 1)
    counts = np.zeros(n_bins)
    for pos in frames:
        counts += np.histogram(pair_distances(pos, box), bins=edges)[0]
    rho = n_part / box**3
    shell = 4.0 / 3.0 * np.pi * (edges[1:]**3 - edges[:-1]**3)
    return 0.5 * (edges[1:] + edges[:-1]), counts / (0.5 * n_part * rho * shell * len(frames))


r_bad, g_bad = rdf_overreach(frames, box)
r_ok, g_ok = radial_distribution(frames, box)

fig, ax = plt.subplots()
ax.plot(r_bad, g_bad, color="C3", lw=1.0, label="histogrammed out to $0.87\\,L$")
ax.plot(r_ok, g_ok, color="C0", lw=1.4, label="correct, stops at $L/2$")
ax.axvline(0.5 * box, color="k", ls="--", lw=1)
ax.text(0.5 * box + 0.05, 2.6, "$L/2$", fontsize=9)
ax.axhline(1.0, color="k", ls=":", lw=0.7)
ax.set(xlabel="$r$", ylabel="$g(r)$", ylim=(0, 3.0),
       title="Past $L/2$ the minimum image convention stops meaning anything")
ax.legend(fontsize=8)
plt.show()

beyond = r_bad > 0.5 * box
print(f"g(r) mean just below L/2 : {g_bad[(r_bad > 2.5) & (r_bad < 0.5 * box)].mean():.4f}")
print(f"g(r) mean beyond L/2     : {g_bad[beyond].mean():.4f}   <- physically meaningless")

# %% [markdown]
# The curve decays towards zero past $L/2$ — not because the material thins out, but because
# the spherical shell of radius $r$ no longer fits inside the cube, so the normalisation
# assumes volume that the simulation does not contain. Someone unfamiliar with the artefact
# would read it as a genuine structural feature.
#
# **The practical limit:** $g(r)$ is only available out to $L/2$. Wanting it further means a
# bigger box, and the box has to grow as the cube of the range you want.
#
# ### 7c. Sampling before equilibrium
#
# The simulation starts on a crystal lattice. If you begin collecting immediately, you are
# averaging the melting process together with the liquid.

# %%
pos_e, box_e = cubic_lattice(6, 0.8)
vel_e = remove_drift(maxwell_velocities(len(pos_e), 1.2, rng=np.random.default_rng(21)))
early, late = [], []


def split_collect(step, p, v):
    (early if step < 1500 else late).append(p.copy())


run(pos_e, vel_e, 0.004, 14000, lambda p: lj_forces(p, box_e), sample_every=50,
    callback=split_collect, thermostat=andersen(1.2, 1.0, rng=np.random.default_rng(22)))

fig, ax = plt.subplots()
for frames_x, label, colour in ((early, f"first {len(early)} frames (still melting)", "C3"),
                                (late, f"last {len(late)} frames (equilibrated)", "C0")):
    r_x, g_x = radial_distribution(frames_x, box_e)
    ax.plot(r_x, g_x, color=colour, label=label)
ax.axhline(1.0, color="k", ls=":", lw=0.7)
ax.set(xlabel="$r$", ylabel="$g(r)$", xlim=(0, 3.2), title="Averaging the transient in")
ax.legend(fontsize=8)
plt.show()

print(f"first-peak height, un-equilibrated : {radial_distribution(early, box_e)[1].max():.3f}")
print(f"first-peak height, equilibrated    : {radial_distribution(late, box_e)[1].max():.3f}")

# %% [markdown]
# The un-equilibrated average carries leftover crystalline order — extra structure that
# simply is not there at equilibrium. This is the same error as `05` §7b, where failing to
# discard the transient biased the Lyapunov exponent. It is the single most common mistake in
# simulation, and it never announces itself: the result is always *a* number.

# %% [markdown]
# ## 8. Cost and comparison
#
# $g(r)$ costs one pass over all pairs per frame, so it is $\mathcal{O}(N^2)$ per frame on
# top of the force evaluation — which is also $\mathcal{O}(N^2)$. In practice it is close to
# free, because you sample every 50–100 steps rather than every step.
#
# | Approach | Gives you | Cost |
# |---|---|---|
# | MD + thermostat (here) | $g(r)$, **and** dynamics: diffusion, viscosity, time correlations | one force evaluation per step |
# | Metropolis MC (`09`) | $g(r)$ and all static equilibrium averages; no dynamics | one *pair* energy per trial move — much cheaper per move |
# | Scattering experiment | $S(k)$, the Fourier transform of $g(r)$ | a synchrotron |
#
# The real choice between MD and Monte Carlo is not speed. It is that **MD gives you time**.
# If you want a diffusion coefficient you need trajectories, and Monte Carlo has none. If you
# only want static averages — $g(r)$, energy, pressure, phase behaviour — Monte Carlo is
# usually the better tool, and it can make moves that no physical dynamics would ever make.
#
# Notebook `09` computes $g(r)$ for this same system by Metropolis sampling. The two
# should agree, and that agreement is the ergodic hypothesis made visible.

# %% [markdown]
# ## 9. Exercises
#
# 1. The Andersen thermostat has a collision rate $\nu$. Measure the self-diffusion
#    coefficient from the mean squared displacement at $\nu = 0.1, 1, 10$ and show it
#    decreases as $\nu$ grows. At what $\nu$ does the thermostat start to change the answer
#    by more than its statistical error?
# 2. Implement the Nosé-Hoover thermostat (a single friction variable $\xi$ with
#    $\dot\xi = (T_{\text{inst}}/T - 1)/\tau^2$ and $\dot{\mathbf{v}} = \mathbf{F} - \xi\mathbf{v}$).
#    Does it reproduce the canonical temperature distribution from §7a? Try it on a single
#    harmonic oscillator and see it fail — this is the known non-ergodicity problem that
#    Nosé-Hoover *chains* were invented to fix.
# 3. Locate the melting transition: scan $T$ at $\rho = 1.0$ and plot the first-peak height
#    of $g(r)$ and the coordination number against $T$. Where do they change character?
# 4. Compute the structure factor $S(k) = 1 + 4\pi\rho\int_0^\infty r^2 \frac{\sin kr}{kr}(g(r)-1)\,\mathrm{d}r$
#    for the liquid. The truncation at $L/2$ will produce ringing in $S(k)$ — what is it, and
#    what would you do about it?
#
# ## 10. References
#
# - Scherer, *Computational Physics*, 3rd ed. — §16.1 (simulation of a Lennard-Jones fluid):
#   §16.1.2 boundary conditions and average pressure, §16.1.3 initial conditions and average
#   temperature, §16.1.4 analysis of the results.
# - Frenkel & Smit, *Understanding Molecular Simulation* — §4.4 is the source of the $g(r)$
#   normalisation used here, and ch. 6 covers thermostats properly.
# - Klimo, *Počítačová fyzika 1*, lecture 2 (`refs/2025/lekce2.pptx`) — ensembles; lecture 4
#   (`lekce4.pptx`) — the NVT Lennard-Jones simulation and radial distribution function.
# - Reference implementation: `refs/2025/Priklady/Metropolis/radialDistribution.m` and
#   `LJ_NVT.m`, which this notebook's `radial_distribution` follows.
# - `refs/Literatura/MD2final.pdf` and *Molecular Simulations: Fundamentals and Practice* —
#   the course's own treatment of ensembles and structure.
