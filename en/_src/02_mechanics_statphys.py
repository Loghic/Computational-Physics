# %% [markdown]
# # 02 — Mechanics and statistical physics
#
# **What this is for.** Molecular dynamics and Monte Carlo both rest on the same small pile
# of classical physics: forces come from potentials, energy is conserved, temperature is not
# a property of a particle but of a crowd, and the Boltzmann factor decides how a crowd
# distributes itself. If those sentences are familiar but not *operational* — if you could
# not compute any of them — this notebook is the gap-filler.
#
# Every concept here gets code, not just a formula. A formula you can nod at; a number you
# have to be right about.
#
# **Read before:** `01_math_toolkit` §1–§4.
# **Feeds into:** `06`/`07` (molecular dynamics), `08`/`09` (Monte Carlo and Metropolis),
# `05` (chaos — where energy conservation and sensitivity to initial conditions collide).

# %%
import numpy as np
import matplotlib.pyplot as plt

from cfphys.md import cubic_lattice, lj_forces, lj_potential, remove_drift, run, kinetic_energy
from cfphys.util import use_style

use_style()
rng = np.random.default_rng(42)

# %% [markdown]
# ## 1. Force is minus the slope of the potential
#
# **In words.** A potential is a landscape. A ball on a hillside rolls downhill, and the
# steeper the hill, the harder it is pushed. That is the whole content of
# $\mathbf{F} = -\nabla U$: force points down the steepest descent of the energy, with
# magnitude equal to the slope.
#
# **The equation.**
#
# $$\mathbf{F} = -\nabla U, \qquad\text{in 1D}\qquad F(x) = -\frac{\mathrm{d}U}{\mathrm{d}x}$$
#
# The minus sign is the entire physics: systems move so as to *lower* their energy. Where
# the slope is zero the force vanishes — that is an equilibrium, stable if the potential
# curves upward there, unstable if downward.
#
# **The code.** Take the Lennard-Jones potential from notebook `06` and check that the
# analytic force really is the negative numerical derivative.

# %%
def lj_force_analytic(r, rcut=2.5):
    """Magnitude of the LJ force, from differentiating 4(r^-12 - r^-6) by hand."""
    return np.where(r < rcut, 24.0 * (2.0 * r**-13.0 - r**-7.0), 0.0)


r = np.linspace(0.9, 2.4, 400)
h = 1e-6
force_numeric = -(lj_potential(r + h) - lj_potential(r - h)) / (2 * h)   # central difference, 01 §2
force_analytic = lj_force_analytic(r)

print(f"max |analytic - numeric| force: {np.abs(force_analytic - force_numeric).max():.2e}")

r_min = 2.0 ** (1 / 6)
fig, ax = plt.subplots()
ax.plot(r, lj_potential(r), label="$U(r)$")
ax.plot(r, force_analytic, label="$F(r) = -\\mathrm{d}U/\\mathrm{d}r$")
ax.axvline(r_min, color="grey", ls=":", lw=1)
ax.axhline(0, color="k", lw=0.5)
ax.annotate("$U$ at its minimum\n$\\Rightarrow$ $F = 0$", xy=(r_min, 0), xytext=(1.45, 2.0),
            arrowprops=dict(arrowstyle="->", lw=1), fontsize=9)
ax.set(xlabel="$r$", ylabel="", ylim=(-3, 5), title="Force is minus the slope")
ax.legend()
plt.show()

# %% [markdown]
# Note where the force is zero: exactly at the bottom of the well, $r = 2^{1/6} \approx 1.122$.
# Inside that the force is positive (repulsion, pushing the pair apart); outside it is
# negative (attraction, pulling them together). Two particles released at rest at any
# separation will oscillate about this point forever — which is the two-particle convergence
# test used in `06` §6.

# %% [markdown]
# ## 2. Phase space
#
# **In words.** The state of a classical particle is not its position. Position alone does
# not tell you what happens next — you also need velocity. The pair $(x, v)$ is the state,
# and the space of all such pairs is **phase space**. A simulation is a curve through it.
#
# **Why you should care.** Three reasons, all of which come back later:
#
# 1. The curve is determined: one point fixes the whole future and the whole past.
# 2. Curves never cross. If two did, the crossing point would have two futures.
# 3. For a conservative system, each curve lies on a surface of constant energy. That is why
#    a plot in phase space tells you instantly whether your integrator is lying to you.
#
# **The code.** The harmonic oscillator $U = \tfrac{1}{2}kx^2$, which is every potential
# minimum when you zoom in far enough.

# %%
def oscillator_phase_curve(x0, v0, k=1.0, n=400):
    """Exact trajectory of a unit-mass harmonic oscillator."""
    omega = np.sqrt(k)
    t = np.linspace(0, 2 * np.pi / omega, n)
    return x0 * np.cos(omega * t) + v0 / omega * np.sin(omega * t), \
           -x0 * omega * np.sin(omega * t) + v0 * np.cos(omega * t)


fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for x0 in (0.4, 0.8, 1.2, 1.6):
    x, v = oscillator_phase_curve(x0, 0.0)
    energy = 0.5 * x0**2
    axes[0].plot(x, v, label=f"$E$ = {energy:.2f}")
axes[0].set(xlabel="$x$", ylabel="$v$", title="Harmonic oscillator: nested closed curves")
axes[0].set_aspect("equal")
axes[0].legend(fontsize=8)

# the pendulum: same idea, but the potential is not a parabola
def pendulum_field(theta, omega):
    return omega, -np.sin(theta)


T, W = np.meshgrid(np.linspace(-2 * np.pi, 2 * np.pi, 400), np.linspace(-3, 3, 400))
energy_pendulum = 0.5 * W**2 - np.cos(T)
axes[1].contour(T, W, energy_pendulum, levels=np.linspace(-1, 4, 18), linewidths=0.9)
axes[1].contour(T, W, energy_pendulum, levels=[1.0], colors="crimson", linewidths=1.8)
axes[1].set(xlabel=r"$\theta$", ylabel=r"$\dot\theta$",
            title="Pendulum: closed orbits inside, running solutions outside")
plt.tight_layout()
plt.show()

# %% [markdown]
# The red curve on the right is the **separatrix** — the energy exactly sufficient to reach
# the top of the swing. Inside it the pendulum swings back and forth; outside it goes over
# the top and keeps rotating. The behaviour changes qualitatively at one energy. Notebook
# `05` is about what happens when you drive such a system and these tidy curves dissolve.

# %% [markdown]
# ## 3. Energy conservation, and why it is the diagnostic
#
# **In words.** Total energy is kinetic plus potential,
# $E = \tfrac{1}{2}m v^2 + U(x)$, and for an isolated system it does not change. Nothing in
# the numerical method enforces this — it is a property of the true solution that a good
# scheme approximately inherits and a bad one destroys. That makes it the perfect test: you
# know the right answer without knowing the solution.
#
# **The code.** The same oscillator, integrated two ways.

# %%
def integrate_oscillator(method, dt, steps, x0=1.0, v0=0.0):
    x, v = x0, v0
    out = np.empty((steps + 1, 3))
    for i in range(steps + 1):
        out[i] = (x, v, 0.5 * v**2 + 0.5 * x**2)
        if method == "euler":
            x, v = x + dt * v, v - dt * x
        else:                                  # velocity Verlet, a = -x
            v_half = v - 0.5 * dt * x
            x = x + dt * v_half
            v = v_half - 0.5 * dt * x
    return out


euler = integrate_oscillator("euler", 0.1, 400)
verlet = integrate_oscillator("verlet", 0.1, 400)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(euler[:, 0], euler[:, 1], lw=0.9, label="explicit Euler")
axes[0].plot(verlet[:, 0], verlet[:, 1], lw=0.9, label="velocity Verlet")
axes[0].set(xlabel="$x$", ylabel="$v$", title="Phase space tells you immediately")
axes[0].set_aspect("equal")
axes[0].legend(fontsize=8)

t = np.arange(401) * 0.1
axes[1].plot(t, euler[:, 2], label="explicit Euler")
axes[1].plot(t, verlet[:, 2], label="velocity Verlet")
axes[1].set(xlabel="time", ylabel="total energy", title="Energy: spiralling out vs bounded")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"Euler  energy after 400 steps: {euler[-1, 2]:.4f}  (started at 0.5000)")
print(f"Verlet energy after 400 steps: {verlet[-1, 2]:.4f}")

# %% [markdown]
# Euler's orbit spirals outward — it is adding energy that is not there. Verlet's orbit is a
# closed curve slightly different from the true one, traversed forever. This is the same
# comparison as `06` §5, stripped down to two variables so you can see the geometry.

# %% [markdown]
# ## 4. Temperature is average kinetic energy
#
# **In words.** A single particle has no temperature. Temperature is a statement about a
# population: how much kinetic energy its members carry *on average*. Heat something and you
# have not changed any one molecule's nature — you have made the whole crowd move faster.
#
# **The equation.** The equipartition theorem says each quadratic degree of freedom holds
# $\tfrac{1}{2}k_B T$ on average. $N$ particles in 3D have $3N$ such degrees of freedom, so
#
# $$\left\langle \sum_i \tfrac{1}{2} m v_i^2 \right\rangle = \frac{3N}{2} k_B T
# \qquad\Longrightarrow\qquad T = \frac{2 \langle E_{\text{kin}} \rangle}{3 N k_B}$$
#
# In reduced units ($k_B = m = 1$) that is just $T = 2E_{\text{kin}} / 3N$. This formula is
# how every MD code reports temperature — including `cfphys`.
#
# **A caveat worth internalising.** The instantaneous value fluctuates, and the fluctuations
# do not vanish as you simulate longer — only the *average* converges. Relative fluctuations
# shrink like $1/\sqrt{N}$, which is why MD with 100 particles is noisy and MD with 100000
# is not. In the canonical ensemble the size of those fluctuations is
#
# $$\frac{\sigma_T}{\langle T \rangle} = \sqrt{\frac{2}{3N}}$$
#
# but plain MD is *not* canonical — it holds total energy fixed, so kinetic and potential
# energy must trade off against each other, and the kinetic fluctuations come out smaller.
# §6 returns to this distinction properly.

# %%
def temperature(vel):
    """Instantaneous temperature from velocities, reduced units."""
    return 2.0 * kinetic_energy(vel) / (3.0 * len(vel))


pos, box = cubic_lattice(6, 0.8)                       # 216 particles
vel = remove_drift(rng.normal(0, np.sqrt(1.4), size=pos.shape))
force_fn = lambda p: lj_forces(p, box)
pos, vel, hist = run(pos, vel, 0.004, 4000, force_fn, sample_every=10)

t = hist["step"] * 0.004
T_inst = 2.0 * hist["kinetic"] / (3.0 * len(pos))
settled = t > 4.0

fig, ax = plt.subplots()
ax.plot(t, T_inst, lw=0.8, label="instantaneous")
ax.axhline(T_inst[settled].mean(), color="crimson",
           label=f"mean after equilibration = {T_inst[settled].mean():.3f}")
ax.set(xlabel="time", ylabel="temperature", title="Temperature fluctuates; its average does not")
ax.legend(fontsize=8)
plt.show()

n_particles = len(pos)
rel = T_inst[settled].std() / T_inst[settled].mean()
canonical = np.sqrt(2 / (3 * n_particles))

print(f"N = {n_particles}")
print(f"mean T                       : {T_inst[settled].mean():.4f}")
print(f"relative spread, measured    : {rel:.4f}")
print(f"relative spread, canonical   : {canonical:.4f}")

# Lebowitz-Percus-Verlet: at fixed energy the spread is reduced by the heat capacity,
#   (sigma_T / T)^2 = (2 / 3N) (1 - 3 / (2 c_V)),   c_V per particle in units of k_B
ratio = (rel / canonical) ** 2
c_v = 3 / (2 * (1 - ratio))
print(f"\nimplied heat capacity c_V    : {c_v:.2f} k_B per particle")
print(f"ideal gas would give         : 1.50 k_B per particle")

# %% [markdown]
# The measured spread is visibly **smaller** than the canonical prediction, and that gap is
# not an error — it is information. At fixed total energy, a kinetic fluctuation upward must
# be paid for out of potential energy, and the system resists. The Lebowitz-Percus-Verlet
# relation makes this quantitative,
#
# $$\left(\frac{\sigma_T}{\langle T\rangle}\right)^{2} = \frac{2}{3N}\left(1 - \frac{3k_B}{2c_V}\right)$$
#
# so running the formula backwards turns a fluctuation measurement into a **heat capacity**
# measurement. The value it returns — around 2.3 $k_B$ per particle — is sensible for a dense
# Lennard-Jones liquid, comfortably above the 1.5 $k_B$ of an ideal gas, because a liquid
# stores energy in its potential as well as its motion.
#
# This is a first taste of a recurring idea: in statistical physics, fluctuations are not
# noise to be averaged away. They *are* the thermodynamic response functions.
#
# Note also that the temperature *dropped* from the 1.4 it was initialised at: the lattice
# melted, and the energy to break it up came out of the kinetic pool. Energy was conserved;
# temperature was not.

# %% [markdown]
# ## 5. The Maxwell-Boltzmann distribution, emerging
#
# **In words.** Collisions do not just randomise velocities — they randomise them into one
# specific shape, and they do it no matter what you start from. That shape is the
# Maxwell-Boltzmann distribution. It is the single most convincing demonstration that
# statistical mechanics is about *attractors*, not assumptions.
#
# **The equation.** For speed $v$ in 3D at temperature $T$ (with $m = k_B = 1$):
#
# $$f(v) = 4\pi v^2 \left(\frac{1}{2\pi T}\right)^{3/2} \exp\!\left(-\frac{v^2}{2T}\right)$$
#
# The $v^2$ factor is geometry — there are more ways to have a large speed than a small one
# — and the exponential is the Boltzmann factor of §7. Their product gives the
# characteristic lopsided peak.
#
# **The code.** Start every particle with *exactly the same speed* and a random direction.
# That is as far from Maxwell-Boltzmann as you can get. Then just let it run.

# %%
def maxwell_boltzmann_pdf(v, T):
    return 4 * np.pi * v**2 * (1 / (2 * np.pi * T)) ** 1.5 * np.exp(-v**2 / (2 * T))


n_side, speed0 = 6, 1.8
pos, box = cubic_lattice(n_side, 0.75)
directions = rng.normal(size=pos.shape)
directions /= np.linalg.norm(directions, axis=1, keepdims=True)
vel = remove_drift(speed0 * directions)                 # every speed identical
speeds_initial = np.linalg.norm(vel, axis=1).copy()

force_fn = lambda p: lj_forces(p, box)
snapshots = {}
for label, n_steps in [("after 50 steps", 50), ("after 500 steps", 450), ("after 4000 steps", 3500)]:
    pos, vel, _ = run(pos, vel, 0.004, n_steps, force_fn, sample_every=n_steps)
    snapshots[label] = np.linalg.norm(vel, axis=1).copy()

T_final = temperature(vel)
grid = np.linspace(0, 4, 300)

fig, axes = plt.subplots(1, 4, figsize=(13, 3.0), sharey=True)
axes[0].hist(speeds_initial, bins=25, range=(0, 4), density=True, color="0.7")
axes[0].set(title="start: one speed only", xlabel="speed", ylabel="density")
for ax, (label, sp) in zip(axes[1:], snapshots.items()):
    ax.hist(sp, bins=25, range=(0, 4), density=True, color="0.7")
    ax.plot(grid, maxwell_boltzmann_pdf(grid, T_final), "crimson", lw=1.8)
    ax.set(title=label, xlabel="speed")
plt.tight_layout()
plt.show()

print(f"final temperature from equipartition: {T_final:.3f}")
print(f"red curve is Maxwell-Boltzmann at that T — nothing was fitted")

# %% [markdown]
# Nothing in the code knows about Maxwell-Boltzmann. The simulation only ever applied
# $\mathbf{F} = m\mathbf{a}$ with a Lennard-Jones force. The distribution is what deterministic
# mechanics *does* to a crowd, given time. This is the physical content of the ergodic
# hypothesis that notebook `09` relies on to justify Monte Carlo.

# %% [markdown]
# ## 6. Ensembles: NVE and NVT
#
# **In words.** An **ensemble** is a statement about what you are holding fixed.
#
# - **Microcanonical (NVE)** — fixed particle number, volume and *energy*. A sealed, perfectly
#   insulated box. This is what plain MD does, because Newton's equations conserve energy.
#   Temperature is an output, and it fluctuates.
# - **Canonical (NVT)** — fixed particle number, volume and *temperature*. A box in contact
#   with a large heat bath. Energy is an output, and it fluctuates. This is what almost every
#   real experiment is, and what Metropolis Monte Carlo (`09`) samples directly.
#
# Realising NVT in MD requires a **thermostat**: a modification to the dynamics that
# exchanges energy with an imaginary bath. Notebook `07` covers them properly; here is the
# simplest correct one, Andersen's — every so often, pick a particle and redraw its velocity
# from Maxwell-Boltzmann at the target temperature. Physically, it just got hit by a bath
# molecule.

# %%
def run_andersen(pos, vel, dt, steps, force_fn, T_target, nu=1.0, rng=None, sample_every=10):
    """MD with an Andersen thermostat: stochastic collisions with a heat bath."""
    from cfphys.md import velocity_verlet
    rng = np.random.default_rng() if rng is None else rng
    forces, potential = force_fn(pos)
    rows = []
    for step in range(steps + 1):
        if step % sample_every == 0:
            k = kinetic_energy(vel)
            rows.append((step, k, potential, k + potential))
        if step < steps:
            pos, vel, forces, potential = velocity_verlet(pos, vel, forces, dt, force_fn)
            hit = rng.random(len(vel)) < nu * dt            # who collided with the bath
            vel[hit] = rng.normal(0, np.sqrt(T_target), size=(hit.sum(), 3))
    return pos, vel, np.array(rows)


pos0, box_e = cubic_lattice(5, 0.8)
vel0 = remove_drift(rng.normal(0, 1.0, size=pos0.shape))
ff_e = lambda p: lj_forces(p, box_e)

_, _, nve = run_andersen(pos0.copy(), vel0.copy(), 0.004, 5000, ff_e, 1.0, nu=0.0,
                         rng=np.random.default_rng(1), sample_every=20)
_, _, nvt = run_andersen(pos0.copy(), vel0.copy(), 0.004, 5000, ff_e, 1.0, nu=2.0,
                         rng=np.random.default_rng(1), sample_every=20)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for data, label in [(nve, "NVE (no thermostat)"), (nvt, "NVT (Andersen)")]:
    t_e = data[:, 0] * 0.004
    axes[0].plot(t_e, data[:, 3], lw=0.9, label=label)
    axes[1].plot(t_e, 2 * data[:, 1] / (3 * len(pos0)), lw=0.8, label=label)
axes[0].set(xlabel="time", ylabel="total energy", title="NVE fixes energy")
axes[1].axhline(1.0, color="k", ls=":", lw=1)
axes[1].set(xlabel="time", ylabel="temperature", title="NVT fixes temperature")
for ax in axes:
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

half = len(nve) // 2
print(f"NVE: energy std {nve[half:, 3].std():.4f}, temperature std "
      f"{(2 * nve[half:, 1] / (3 * len(pos0))).std():.4f}")
print(f"NVT: energy std {nvt[half:, 3].std():.4f}, temperature std "
      f"{(2 * nvt[half:, 1] / (3 * len(pos0))).std():.4f}")

# %% [markdown]
# The trade is explicit: NVE pins the energy and lets temperature wander; NVT pins the mean
# temperature and lets energy wander. Neither is more correct — they answer different
# questions. Use NVE when you want honest dynamics, NVT when you want equilibrium averages
# at a temperature you chose.

# %% [markdown]
# ## 7. The Boltzmann factor and entropy
#
# **In words.** Why do systems at a given temperature settle into particular states? Because
# of a competition. Low-energy states are individually more likely, but there are usually far
# more high-energy states to choose from. Temperature sets the exchange rate between these
# two pressures.
#
# **The equations.** The probability of a state with energy $E_i$ at temperature $T$ is
#
# $$p_i = \frac{1}{Z} e^{-E_i / k_B T}, \qquad Z = \sum_j e^{-E_j / k_B T}$$
#
# and the Shannon entropy of that distribution is
#
# $$S = -k_B \sum_i p_i \ln p_i$$
#
# which is maximal when everything is equally likely and zero when one state is certain.
#
# **Why this is the key equation of the whole collection.** The ratio of two probabilities,
# $p_j / p_i = e^{-(E_j - E_i)/k_B T}$, depends only on the energy *difference* — the
# normalisation $Z$ cancels. $Z$ is hopeless to compute for anything interesting, so that
# cancellation is what makes Metropolis Monte Carlo (`09`) possible at all.

# %%
def boltzmann(energies, T):
    w = np.exp(-(energies - energies.min()) / T)        # shift for numerical safety
    return w / w.sum()


def shannon_entropy(p):
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


levels = np.arange(5, dtype=float)                       # equally spaced levels 0..4
temps = np.logspace(-1, 1.3, 200)
populations = np.array([boltzmann(levels, T) for T in temps])
entropies = np.array([shannon_entropy(p) for p in populations])

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for i in range(len(levels)):
    axes[0].semilogx(temps, populations[:, i], label=f"$E$ = {levels[i]:.0f}")
axes[0].set(xlabel="temperature", ylabel="occupation probability",
            title="Cold: everyone in the ground state. Hot: everyone everywhere")
axes[0].legend(fontsize=8)

axes[1].semilogx(temps, entropies)
axes[1].axhline(np.log(len(levels)), color="crimson", ls="--", lw=1,
                label=f"$\\ln {len(levels)}$ = {np.log(len(levels)):.3f}, all states equal")
axes[1].set(xlabel="temperature", ylabel="Shannon entropy $S$", title="Entropy rises with temperature")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

for T_demo in (0.2, 1.0, 5.0):
    p = boltzmann(levels, T_demo)
    print(f"T = {T_demo:4.1f}   p = [{', '.join(f'{x:.3f}' for x in p)}]   S = {shannon_entropy(p):.3f}")

# %% [markdown]
# Two limits worth remembering. As $T \to 0$ the system freezes into its ground state and
# $S \to 0$: one state, no uncertainty. As $T \to \infty$ every state becomes equally likely
# and $S \to \ln(\text{number of states})$: maximum uncertainty. Everything interesting
# happens in between, where energy and entropy are comparably important — which is exactly
# the free energy $F = E - TS$ that drives phase transitions.
#
# The same Shannon entropy reappears in notebook `05` as a measure of how thoroughly a
# chaotic map explores its attractor. It is the same quantity doing the same job: counting
# how many possibilities are genuinely in play.

# %% [markdown]
# ## 8. Exercises
#
# 1. §4 showed relative temperature fluctuations matching $\sqrt{2/3N}$. Verify the scaling:
#    run the same simulation at $N = 64, 216, 512$ and plot the relative spread against $N$
#    on log-log axes. What slope do you get?
# 2. The Andersen thermostat in §6 has a collision rate $\nu$. What happens to the dynamics
#    as $\nu \to \infty$? Compute the mean squared displacement for $\nu = 0.1, 1, 100$ and
#    explain why a thermostat that controls temperature well can still ruin a diffusion
#    measurement.
# 3. Derive the Maxwell-Boltzmann speed distribution from the Boltzmann factor: start from
#    $p(\mathbf{v}) \propto e^{-v^2/2T}$, convert to a distribution over speed by multiplying
#    by the area of a sphere of radius $v$, and normalise. Check your constant numerically
#    against §5.
# 4. For the five-level system in §7, compute the mean energy $\langle E \rangle$ and the
#    heat capacity $C = \mathrm{d}\langle E\rangle / \mathrm{d}T$ as functions of $T$. The
#    heat capacity has a peak — what sets its position?
#
# ## 9. References
#
# - Scherer, *Computational Physics*, 3rd ed. — ch. 16 (thermodynamic systems; §16.1.3
#   covers initial conditions and average temperature directly), ch. 15 (molecular mechanics).
# - Stickler & Schachinger, *Basic Concepts in Computational Physics*, 2nd ed. — the
#   statistical-physics and molecular-dynamics chapters.
# - Klimo, *Počítačová fyzika 1*, lecture 2 (`refs/2025/lekce2.pptx`) — ensembles and
#   initial conditions; lecture 3 (`lekce3.pptx`) — the statistical-physics framing of
#   Monte Carlo.
# - `refs/Literatura/Molecular Simulations: Fundamentals and Practice` — ensembles and
#   thermostats in more depth than this primer gives.
