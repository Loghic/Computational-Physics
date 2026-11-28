# %% [markdown]
# # 24 — Genetic algorithms and expert systems
#
# **What this is for.** Two methods that predate neural networks, are still used, and solve
# problems the rest of this collection cannot touch.
#
# Every optimiser in notebooks `22`–`23` needed a **gradient**. That is a strong
# requirement: it rules out discrete parameters, discontinuous objectives, simulation
# outputs, and anything where the only way to score a candidate is to run an experiment.
# A **genetic algorithm** needs nothing but the ability to compare two candidates, and §5
# measures what that generality costs and where it pays.
#
# An **expert system** is the opposite extreme from a neural network: all knowledge is
# explicit IF-THEN rules, nothing is learned, and every conclusion arrives with the chain
# of reasoning that produced it. §8 builds one that decides which model a plasma needs —
# and it independently reproduces the modelling choices notebooks `11`, `18` and `21` made.
#
# **Read before:** `09_metropolis_markov` §2 (the Metropolis criterion, which reappears here
# as simulated annealing and is the comparison baseline in §5), `22_neural_networks` §7a
# (gradient-based optimisers, the other baseline).
# **Next:** `25_kriging_gp` is a third answer to the same question — how do you optimise
# something expensive that you cannot differentiate?

# %%
import numpy as np
import matplotlib.pyplot as plt
import scipy.constants as sc
from scipy.optimize import minimize

from cfphys.ml import (Rule, TEST_FUNCTIONS, forward_chain, genetic_minimise,
                       simulated_annealing)
from cfphys.util import use_style

use_style()

# %% [markdown]
# ## 2. Theory
#
# ### The genetic algorithm
#
# Keep a **population** of candidate solutions. Each generation:
#
# 1. **Evaluate** the objective for every individual.
# 2. **Select** parents, biased towards the better ones.
# 3. **Recombine** pairs of parents into children.
# 4. **Mutate** the children slightly.
# 5. **Replace** the population, usually keeping the best few unchanged (*elitism*).
#
# Each step has a standard choice and a reason for it:
#
# **Selection.** *Tournament* selection picks the best of $k$ random individuals. It depends
# only on *order*, so it is invariant to any monotone rescaling of the objective — which
# matters, because a bare fitness-proportional (*roulette*) scheme has selection pressure
# that depends on the objective's units and offset. §7c measures the difference.
#
# **Recombination.** For real-valued parameters, **BLX-$\alpha$** samples the child
# uniformly from the interval its parents span, widened by $\alpha$ on each side:
#
# $$x_{\text{child}} \sim \mathcal{U}\left[\min(x_a, x_b) - \alpha\,|x_a - x_b|,\;
# \max(x_a, x_b) + \alpha\,|x_a - x_b|\right]$$
#
# This is better than the textbook bit-string crossover, which imposes an arbitrary binary
# encoding on a continuous space and makes the algorithm's behaviour depend on where the
# bits happen to fall.
#
# **Mutation.** Gaussian, with a width scaled to the search box. Its job is to maintain
# **diversity**: without it the population converges to copies of one individual, selection
# and recombination can then produce nothing new, and the search stops dead. §7a shows that
# happening.
#
# ### Why it can work where gradients cannot
#
# A gradient method follows the local slope and so finds the *nearest* local minimum. On a
# function with $10^d$ local minima — Rastrigin, below — that is almost never the global
# one, and random restarts do not help because there are far too many basins to sample.
#
# A GA's population covers many basins at once, and recombination can combine good partial
# solutions from different basins. Nothing guarantees it finds the global optimum, and it is
# catastrophically inefficient on an easy problem (§7b). But on a rugged landscape it is
# often the only thing that works.
#
# ### Simulated annealing, for contrast
#
# A single walker taking Metropolis steps (`09` §2) with a temperature that cools:
#
# $$P(\text{accept}) = \min\!\left(1, e^{-\Delta f/T}\right),
# \qquad T(k) = T_0\left(\frac{T_{\text{end}}}{T_0}\right)^{k/N}$$
#
# Early on, almost everything is accepted and the walker explores; late on, only
# improvements are, and it settles. The same algorithm as notebook `09`'s Ising sampler, used
# as an optimiser rather than a sampler. §5 runs it on an identical budget.
#
# ### Expert systems
#
# Knowledge as rules: `IF conditions THEN conclusion`. **Forward chaining** repeatedly fires
# whichever rules match the facts, adding their conclusions to the fact base, until nothing
# new is derived. Rules may fire on other rules' conclusions, so chains build up.
#
# The properties that matter, and they are exactly the complement of a neural network's:
#
# | | expert system | neural network |
# |---|---|---|
# | Knowledge | explicit rules, written by a human | implicit weights, fitted |
# | Needs training data | **no** | yes, usually a lot |
# | Explains its answer | **yes — the rule trace *is* the explanation** | no |
# | Handles a case outside its rules | says nothing | **guesses, confidently** |
# | Fixing a wrong answer | edit one rule | retrain, and hope |
# | Scales to perception | no | **yes** |
#
# They went out of fashion for good reasons — rule bases do not scale and nobody could write
# rules for vision. But in a narrow, well-understood domain where auditability matters, they
# remain the right tool, which is why they survive in medical and engineering decision
# support.

# %% [markdown]
# ## 3. The core algorithm
#
# ```python
# pop = rng.uniform(lo, hi, (pop_size, d))
# fit = objective(pop)
# for gen in range(generations):
#     elites  = pop[np.argsort(fit)[:elite]]
#     parents = tournament_select(fit, 2 * n_children, rng=rng)
#     pa, pb  = pop[parents[:n_children]], pop[parents[n_children:]]
#
#     span = np.abs(pa - pb)                                   # BLX-alpha crossover
#     kids = rng.uniform(np.minimum(pa, pb) - a * span,
#                        np.maximum(pa, pb) + a * span)
#     kids = np.where(rng.random((n_children, 1)) < p_crossover, kids, pa)
#
#     mask = rng.random((n_children, d)) < p_mutate            # Gaussian mutation
#     kids = np.clip(kids + mask * rng.normal(0, sigma, kids.shape) * width, lo, hi)
#
#     pop = np.vstack([elites, kids])
#     fit = objective(pop)
# ```
#
# No gradient, no Hessian, no line search, no continuity assumption. The objective is called
# once per generation on the whole population, which also means a GA parallelises trivially.
#
# ## 4. Minimal example: the landscape

# %%
grid = np.linspace(-5.12, 5.12, 400)
GX, GY = np.meshgrid(grid, grid)
pts = np.stack([GX.ravel(), GY.ravel()], axis=1)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, name in zip(axes, ("sphere", "rastrigin", "ackley")):
    Z = TEST_FUNCTIONS[name](pts).reshape(GX.shape)
    im = ax.contourf(GX, GY, Z, levels=40, cmap="viridis")
    ax.plot(0, 0, "r*", ms=14, label="global minimum")
    ax.set(title=name, aspect="equal")
    fig.colorbar(im, ax=ax, fraction=0.046)
axes[0].legend(fontsize=8)
fig.suptitle("All three have their global minimum at the origin, value 0")
fig.tight_layout()
plt.show()

result = genetic_minimise(TEST_FUNCTIONS["rastrigin"], [(-5.12, 5.12)] * 2,
                          pop_size=50, generations=200, seed=0)
print(f"Rastrigin in 2D: GA found f = {result.fun:.3e} at "
      f"x = {np.round(result.x, 6)} using {result.n_eval} evaluations")

# %% [markdown]
# `sphere` is convex with one minimum. `rastrigin` is a parabola with a cosine ripple, giving
# roughly $10^d$ local minima — 100 in the plot, $10^{10}$ in ten dimensions. `ackley` is
# nearly flat far out with a narrow deep well at the origin, so there is almost no useful
# gradient to follow until you are already close.
#
# ## 5. The comparison: equal budget, three methods
#
# 10,000 objective evaluations each. The GA gets 50 individuals × 200 generations,
# simulated annealing gets 10,000 steps, and L-BFGS-B gets as many random restarts as fit in
# the budget.

# %%
BUDGET = 10000
print(f"{'function':10s} {'d':>3s} {'GA':>12s} {'annealing':>12s} {'L-BFGS-B':>12s} "
      f"{'restarts':>9s}")
for name in ("sphere", "rastrigin", "ackley"):
    fn = TEST_FUNCTIONS[name]
    for d in (2, 5, 10):
        bounds = [(-5.12, 5.12)] * d
        ga = genetic_minimise(fn, bounds, pop_size=50, generations=200, seed=0)
        sa = simulated_annealing(fn, bounds, steps=BUDGET, seed=0)
        rng = np.random.default_rng(0)
        best, used, n_restart = np.inf, 0, 0
        while used < BUDGET:
            res = minimize(lambda x: float(fn(x[None, :])[0]),
                           rng.uniform(-5.12, 5.12, d), method="L-BFGS-B", bounds=bounds)
            used += res.nfev
            n_restart += 1
            best = min(best, float(res.fun))
        print(f"{name:10s} {d:3d} {ga.fun:12.4e} {sa.fun:12.4e} {best:12.4e} {n_restart:9d}")

# %% [markdown]
# The table splits cleanly in two.
#
# **On `sphere`, the gradient method wins by thirteen orders of magnitude** at $d = 10$:
# $1.9\times10^{-16}$ against the GA's $1.6\times10^{-3}$. The function is convex and smooth,
# L-BFGS-B converges quadratically, and the GA is doing a randomised search of a space whose
# structure it refuses to exploit. (The GA's $1.9\times10^{-86}$ at $d=2$ is not accuracy —
# it is BLX-$\alpha$ collapsing the whole population onto one point, which happens to be the
# right one in two dimensions.)
#
# **On `rastrigin` and `ackley`, the GA wins at every dimension.** At $d = 10$ Rastrigin: GA
# 3.87, L-BFGS-B 27.9, annealing 53.4. The gradient method is **seven times worse**, and the
# reason is in the restart column: 48 restarts against $\sim10^{10}$ local minima. Random
# restarts are hopeless when the basins outnumber the budget by eight orders of magnitude.
#
# Simulated annealing is the worst of the three on every multimodal case. One walker, however
# cleverly cooled, explores far less than 50 of them.
#
# ### Is that one lucky seed?

# %%
fn = TEST_FUNCTIONS["rastrigin"]
bounds = [(-5.12, 5.12)] * 5
print("Rastrigin, d = 5, 20 independent seeds, 'success' means f < 1.0")
print(f"{'method':20s} {'median':>10s} {'best':>10s} {'worst':>10s} {'success':>9s}")
for label, run in (
        ("GA", lambda s: genetic_minimise(fn, bounds, pop_size=50, generations=200,
                                          seed=s).fun),
        ("annealing", lambda s: simulated_annealing(fn, bounds, steps=BUDGET, seed=s).fun)):
    vals = np.array([run(s) for s in range(20)])
    print(f"{label:20s} {np.median(vals):10.4f} {vals.min():10.4f} {vals.max():10.4f} "
          f"{np.mean(vals < 1.0) * 100:8.0f}%")

vals = []
for s in range(20):
    rng = np.random.default_rng(s)
    best, used = np.inf, 0
    while used < BUDGET:
        res = minimize(lambda x: float(fn(x[None, :])[0]), rng.uniform(-5.12, 5.12, 5),
                       method="L-BFGS-B", bounds=bounds)
        used += res.nfev
        best = min(best, float(res.fun))
    vals.append(best)
vals = np.array(vals)
print(f"{'L-BFGS-B + restarts':20s} {np.median(vals):10.4f} {vals.min():10.4f} "
      f"{vals.max():10.4f} {np.mean(vals < 1.0) * 100:8.0f}%")

# %% [markdown]
# **The GA succeeds on 20 out of 20 seeds, and its worst run is still 0.0000.** Annealing and
# L-BFGS-B succeed on **none**, ever.
#
# The L-BFGS-B median of 3.98 is informative: Rastrigin's local minima sit on an integer
# lattice and each unit offset costs about 1.0, so 3.98 means the gradient method reliably
# lands four coordinates away from the optimum. It is not failing randomly — it is
# succeeding at the wrong problem, which is finding a local minimum.
#
# ## 6. Convergence behaviour

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
ga = genetic_minimise(fn, bounds, pop_size=50, generations=200, seed=0)
sa = simulated_annealing(fn, bounds, steps=BUDGET, seed=0)
axes[0].semilogy(np.array(ga.history["generation"]) * 50, ga.history["best"],
                 label="GA, best in population")
axes[0].semilogy(np.array(ga.history["generation"]) * 50, ga.history["mean"], "--",
                 label="GA, population mean")
axes[0].semilogy(sa.history["step"], sa.history["best"], label="annealing, best so far")
axes[0].semilogy(sa.history["step"], sa.history["current"], ":", lw=0.8, alpha=0.7,
                 label="annealing, current")
axes[0].set(xlabel="objective evaluations", ylabel="f", title="Rastrigin, d = 5")
axes[0].legend(fontsize=8)
axes[1].plot(ga.history["generation"], ga.history["diversity"])
axes[1].set(xlabel="generation", ylabel="mean normalised spread",
            title="population diversity: the resource being spent")
fig.tight_layout()
plt.show()

# %% [markdown]
# The GA's population mean tracks its best closely — selection is pulling the whole
# population along, not just one lucky individual. Annealing's *current* value stays noisy
# throughout, because at any nonzero temperature it keeps accepting uphill moves; only its
# best-so-far is monotone.
#
# The right panel is the one to internalise. **Diversity is a resource that is consumed.** It
# starts high, falls as selection concentrates the population, and once it reaches zero the
# search is over whether or not it has found anything. Mutation is what replenishes it, and
# §7a measures the balance.
#
# ## 7. Failure modes
#
# ### 7a. Premature convergence

# %%
print(f"{'p_mutate':>9s} {'sigma':>7s} {'best f':>12s} {'diversity, gen 10':>19s} "
      f"{'diversity, gen 200':>20s}")
runs = {}
for p_mut, sigma in ((0.0, 0.2), (0.01, 0.2), (0.1, 0.2), (0.3, 0.2),
                     (0.1, 0.02), (0.1, 0.5)):
    res = genetic_minimise(fn, bounds, pop_size=50, generations=200, p_mutate=p_mut,
                           sigma_mutate=sigma, seed=0)
    runs[(p_mut, sigma)] = res
    print(f"{p_mut:9.2f} {sigma:7.2f} {res.fun:12.4e} "
          f"{res.history['diversity'][10]:19.4f} {res.history['diversity'][-1]:20.4f}")

fig, ax = plt.subplots(figsize=(6.8, 4.3))
for key, style in (((0.0, 0.2), "C3-"), ((0.1, 0.2), "C2-"), ((0.3, 0.2), "C0-")):
    res = runs[key]
    ax.plot(res.history["generation"], res.history["diversity"], style,
            label=rf"$p_m$ = {key[0]}, $\sigma$ = {key[1]}, final f = {res.fun:.2e}")
ax.set(xlabel="generation", ylabel="mean normalised spread",
       title="too little mutation and it dies; too much and it never settles")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# With **zero mutation the diversity reaches exactly 0.0000** by generation 200 — every
# individual is an identical copy — and the search freezes at $f = 5.89$. Selection and
# recombination of identical parents produce identical children; there is no mechanism left
# to generate anything new. The algorithm is still running and will never improve again.
#
# At the other end, $p_m = 0.3$ keeps diversity at 0.165 and scores $f = 1.42$: so much of
# the population is being randomised each generation that good solutions are destroyed as
# fast as they are found. This is a GA degenerating into random search.
#
# The optimum is $p_m = 0.1$ at $f = 2.6\times10^{-9}$ — a **nine-orders-of-magnitude**
# spread across a parameter range that all looks reasonable. The mutation *width* matters
# just as much: $\sigma = 0.02$ gives $f = 2.98$ (too timid to escape a basin), $\sigma =
# 0.5$ gives $2.6\times10^{-10}$.
#
# ### 7b. On an easy problem a GA is embarrassing
#
# Worth stating plainly, since §5 buried it in a table: on the convex `sphere` function at
# $d = 10$, L-BFGS-B reaches $1.9\times10^{-16}$ and the GA reaches $1.6\times10^{-3}$. Thirteen
# orders of magnitude, on the same budget.
#
# A GA ignores all local structure by design. Where that structure exists and is useful,
# ignoring it is simply waste. **Check whether your problem is actually hard before reaching
# for a method that assumes it is.**
#
# ### 7c. Selection scheme

# %%
print("Rastrigin, d = 5, 10 seeds each")
for selector in ("tournament", "roulette"):
    vals = np.array([genetic_minimise(fn, bounds, selector=selector, seed=s).fun
                     for s in range(10)])
    print(f"  {selector:11s} median {np.median(vals):9.4f}   "
          f"success {np.mean(vals < 1.0) * 100:3.0f}%")

# %% [markdown]
# Tournament selection succeeds on 100% of seeds, rank-based roulette on 50%. Roulette
# spreads its selection probability over the whole population by rank, so the pressure
# towards the best individuals is weaker and good solutions are diluted before they can be
# refined.
#
# ### 7d. There is no convergence criterion
#
# Every other method in this collection has a stopping rule with something behind it: a
# residual norm, a CFL condition, an error estimate. A GA has a generation count. Its best
# value is monotone (because of elitism), so it never gets worse — and that monotonicity
# tells you nothing about whether another 200 generations would find something better. In
# §7a, two runs that both looked converged differed by nine orders of magnitude.
#
# ## 8. Expert systems: deciding which model a plasma needs
#
# A rule base that takes three numbers — electron density, temperature, system size — derives
# the dimensionless parameters, and concludes which of the methods in this collection
# applies.

# %%
def plasma_facts(n_e: float, T_eV: float, L: float, Z: float = 1.0) -> dict:
    """Dimensionless parameters of a plasma, from n_e [m^-3], T_e [eV] and L [m]."""
    T = T_eV * sc.e / sc.k
    T_fermi = sc.hbar ** 2 / (2 * sc.m_e * sc.k) * (3 * np.pi ** 2 * n_e) ** (2 / 3)
    a_ws = (3.0 / (4 * np.pi * n_e)) ** (1 / 3)                  # Wigner-Seitz radius
    gamma = (sc.e ** 2 / (4 * np.pi * sc.epsilon_0 * a_ws)) / (sc.k * T)
    lam_debye = np.sqrt(sc.epsilon_0 * sc.k * T / (n_e * sc.e ** 2))
    n_debye = n_e * (4 / 3) * np.pi * lam_debye ** 3
    ln_lambda = max(np.log(12 * np.pi * n_debye / Z), 2.0)
    nu_ei = 2.91e-12 * n_e * Z * ln_lambda * T_eV ** -1.5        # NRL formulary, s^-1
    mfp = np.sqrt(sc.k * T / sc.m_e) / nu_ei
    return {"theta": T / T_fermi, "Gamma": gamma, "knudsen": mfp / L,
            "L_over_lamD": L / lam_debye,
            "kT_over_mc2": sc.k * T / (sc.m_e * sc.c ** 2)}


# Rules on the raw numbers, then rules that fire on other rules' conclusions.
RULES = [
    Rule("degenerate", (lambda f: f["theta"] < 1.0,), "degenerate"),
    Rule("classical", (lambda f: f["theta"] >= 1.0,), "classical"),
    Rule("strongly coupled", (lambda f: f["Gamma"] >= 1.0,), "strongly coupled"),
    Rule("weakly coupled", (lambda f: f["Gamma"] < 1.0,), "weakly coupled"),
    Rule("relativistic", (lambda f: f["kT_over_mc2"] > 0.1,), "relativistic"),
    Rule("collisionless", (lambda f: f["knudsen"] > 1.0,), "collisionless"),
    Rule("collisional", (lambda f: f["knudsen"] <= 0.01,), "collisional"),
    Rule("transitional", (lambda f: 0.01 < f["knudsen"] <= 1.0,), "transitional"),
    Rule("quasineutral", (lambda f: f["L_over_lamD"] > 100.0,), "quasineutral"),
    Rule("ideal EOS ok", (lambda f: f.get("classical"), lambda f: f.get("weakly coupled")),
         "ideal gas EOS is adequate (21 S4)"),
    Rule("needs real EOS",
         (lambda f: f.get("degenerate") or f.get("strongly coupled"),),
         "needs a tabulated EOS (21 S2)"),
    Rule("Spitzer ok", (lambda f: f.get("weakly coupled"), lambda f: f.get("classical")),
         "Spitzer-Harm conductivity applies (21 S5)"),
    Rule("fluid model", (lambda f: f.get("collisional"), lambda f: f.get("quasineutral")),
         "a fluid / ALE model is appropriate (18-21)"),
    Rule("kinetic model", (lambda f: f.get("collisionless"),),
         "a kinetic / PIC model is required (11)"),
    Rule("flux limiter", (lambda f: f.get("transitional"),),
         "conduction needs a flux limiter (21 S7b)"),
]

CASES = {"laser corona (PALS-like)": (1e27, 1000.0, 100e-6),
         "solid-density Al target": (1e29, 1.0, 10e-6),
         "tokamak core (ITER-like)": (1e20, 10000.0, 2.0),
         "solar wind at 1 AU": (5e6, 10.0, 1.5e11),
         "ICF hot spot": (1e31, 5000.0, 50e-6)}

for case, (n_e, T_eV, L) in CASES.items():
    facts = plasma_facts(n_e, T_eV, L)
    _, trace = forward_chain(RULES, facts)
    print(f"\n{case}:  n_e = {n_e:.0e} m^-3,  T_e = {T_eV:g} eV,  L = {L:.0e} m")
    print(f"   T/T_F = {facts['theta']:.3g}   Gamma = {facts['Gamma']:.3g}   "
          f"Kn = {facts['knudsen']:.3g}   L/lam_D = {facts['L_over_lamD']:.3g}")
    for rule, conclusion in trace:
        print(f"      [{rule:17s}] -> {conclusion}")

# %% [markdown]
# Fifteen rules, no training data, and the conclusions are correct across six orders of
# magnitude in temperature and twenty-five in density:
#
# - **The laser corona** is classical and weakly coupled, but transitional with $Kn = 0.13$ —
#   so conduction needs a flux limiter. That is exactly what notebook `21` §7b *measured*,
#   where Spitzer-Härm asked for 12.8 times the free-streaming flux. The rule base reaches
#   the same conclusion from dimensional analysis alone.
# - **The solid-density aluminium target** is degenerate ($T/T_F = 0.127$) and strongly
#   coupled ($\Gamma = 10.8$), so it needs a tabulated EOS — notebook `21` §4's point about
#   the ideal gas law predicting 3,106 bar for water at rest.
# - **The tokamak core** has $Kn = 3{,}190$: collisionless, so a fluid model is invalid and
#   notebook `11`'s PIC approach is required.
# - **The solar wind** is also transitional, which is a real and long-standing problem in
#   heliospheric physics for exactly the reason the rule gives.
#
# Two properties of this output that no trained model offers.
#
# **It explains itself.** The trace *is* the reasoning. If you disagree with "needs a
# flux limiter", you can see it came from `transitional`, which came from $Kn = 0.13$, and
# argue about the 0.01–1.0 thresholds rather than about a weight matrix.
#
# **It fails silently in the opposite direction to a network.** Give it a case none of the
# rules cover and it derives *nothing* — no conclusion, rather than a confident wrong one.
# For a decision-support tool that is the right failure mode, and it is why these systems
# persist in domains where being wrong is expensive.
#
# The limitation is equally clear: those fifteen rules and four thresholds were written by
# hand, and every one encodes a judgement. A rule base for a genuinely complex domain runs to
# thousands of rules that interact in ways nobody can audit — which is what killed expert
# systems as a general approach in the late 1980s, and what neural networks were brought in
# to replace.
#
# ### Comparison
#
# | | GA | annealing | gradient | expert system |
# |---|---|---|---|---|
# | Needs a gradient | no | no | **yes** | — |
# | Needs continuity | no | no | **yes** | — |
# | Needs training data | no | no | no | **no** |
# | Convex problems | poor | poor | **excellent** | — |
# | Rugged landscapes | **best here** | poor | poor | — |
# | Parallelises | **trivially** | badly | moderately | trivially |
# | Convergence guarantee | **none** | asymptotic only | local, provable | terminates |
# | Explains itself | no | no | no | **yes** |
# | Tuning parameters | many (§7a) | cooling schedule | step size | the rules |
#
# **A practical rule.** Try the gradient method first; it is cheap and if the problem is easy
# it wins by orders of magnitude. Reach for a GA when the objective is not differentiable,
# when the parameters are discrete, when the landscape is known to be rugged, or when the
# objective is a *simulation* — which is the laser-plasma case, and leads directly to the
# next notebook. When each evaluation is expensive, even a GA's 10,000 calls are too many,
# and `25`–`26` are about getting the answer in dozens.

# %% [markdown]
# ## 9. Exercises
#
# 1. The GA here is real-coded. Implement the classical **bit-string** version — encode each
#    parameter as 16 bits, use one-point crossover and bit-flip mutation — and compare on
#    Rastrigin. Then check whether the result depends on where the bit boundaries fall
#    relative to the optimum, which is the objection to binary encoding in §2.
# 2. Use the GA on a genuinely non-differentiable objective: find the ground state of the 2D
#    Ising spin glass from notebook `09` with random $\pm J$ couplings. Compare against
#    `09`'s own Metropolis sampler at low temperature. Which finds the lower energy, and how
#    does the answer change with lattice size?
# 3. §7d noted there is no convergence criterion. Design one from the diversity measure in
#    §6: stop when diversity falls below a threshold *and* the best value has not improved
#    for $k$ generations. Calibrate it on the 20 seeds of §5 — how often does it stop too
#    early?
# 4. Extend the rule base of §8 with a **two-temperature** rule: if the electron-ion
#    equilibration time exceeds the hydrodynamic time, conclude that separate $T_e$ and $T_i$
#    are needed (`21` §2). Which of the five cases does it fire on?
#
# ## 10. References
#
# - Klimo, *Počítačová fyzika 1*, lecture 10 (`refs/2025/lekce10.pptx`) — the AI methods
#   section of the course.
# - Holland, *Adaptation in Natural and Artificial Systems*, University of Michigan Press
#   1975 — the genetic algorithm.
# - Goldberg, *Genetic Algorithms in Search, Optimization and Machine Learning*,
#   Addison-Wesley 1989 — selection schemes, including the roulette/tournament comparison
#   of §7c.
# - Eshelman, Schaffer, *Real-coded genetic algorithms and interval schemata*, in
#   *Foundations of Genetic Algorithms 2* (1993) 187 — BLX-$\alpha$ crossover.
# - Kirkpatrick, Gelatt, Vecchi, *Optimization by simulated annealing*, Science 220 (1983)
#   671 — the annealing baseline of §5.
# - Rastrigin, *Systems of Extremal Control*, Nauka 1974; Ackley, *A Connectionist Machine
#   for Genetic Hillclimbing*, Kluwer 1987 — the test functions of §4.
# - Jackson, *Introduction to Expert Systems*, 3rd ed., Addison-Wesley 1998 — forward
#   chaining.
# - Huba, *NRL Plasma Formulary*, Naval Research Laboratory 2019 — the collision frequency
#   and the dimensionless parameters of §8.
# - Implementation: `shared/cfphys/ml/ga.py`, `shared/cfphys/ml/expert.py`.
