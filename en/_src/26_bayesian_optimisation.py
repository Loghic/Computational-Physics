# %% [markdown]
# # 26 — Bayesian optimisation
#
# **What this is for.** Optimising something you can barely afford to evaluate.
#
# Notebook `24`'s genetic algorithm spent 10,000 objective evaluations and was the right
# tool for a rugged landscape. Now suppose each evaluation is a laser shot at PALS, a
# wind-tunnel hour, or a two-day ALE simulation from notebook `19`. The budget is **twenty**.
# Every method so far is out: no gradient exists, a GA has not finished its first few
# generations, and a grid search in five dimensions cannot place two points per axis.
#
# Bayesian optimisation is the answer, and it is built directly on notebook `25`. Fit a
# Gaussian process to what you have measured — which gives a mean *and* an honest
# uncertainty everywhere — then let an **acquisition function** collapse that pair into one
# score, and spend your next evaluation wherever the score is highest. The expensive function
# is called once per iteration; all the searching happens on the cheap surrogate.
#
# The measurements: §5 finds BO beating random search by **five orders of magnitude** on 25
# evaluations in 1D, §7a shows probability-of-improvement reliably converging to a decoy
# basin, and §7c finds BO's advantage decaying from 57× to 1.4× as the dimension goes from
# 1 to 12.
#
# **Read before:** `25_kriging_gp` (the GP posterior and its variance — §6 there is the
# reason any of this works), `24_genetic_expert` §5 (the optimisers being compared against),
# `08_monte_carlo_sampling` §2 (why random search is the baseline to beat).
# **Next:** this closes Part 5 and the collection's methods. `INDEX.md` maps it all back onto
# the course and exam topics.

# %%
import numpy as np
import matplotlib.pyplot as plt

from cfphys.ml import (ACQUISITIONS, bayes_optimise, expected_improvement,
                       lower_confidence_bound, probability_of_improvement, random_search,
                       surrogate_surface)
from cfphys.ml.ga import TEST_FUNCTIONS, genetic_minimise
from cfphys.util import use_style

use_style()

# %% [markdown]
# ## 2. Theory
#
# ### The loop
#
# 1. Evaluate the objective at a few initial points, usually random.
# 2. Fit a **surrogate** — a Gaussian process (`25`) — to everything measured so far.
# 3. Maximise an **acquisition function** $a(x)$, built from the surrogate's mean
#    $\mu(x)$ and standard deviation $\sigma(x)$, over the whole domain.
# 4. Evaluate the *real* objective at the maximiser. Go to 2.
#
# Step 3 is itself an optimisation, but of something cheap, differentiable and already
# known — so it can be done by brute force. The expensive function is touched exactly once
# per iteration.
#
# ### The exploration-exploitation problem
#
# The surrogate offers two reasons to sample a point: the mean is low (it looks good), or the
# variance is high (we know nothing). Chasing only the first gets stuck in the first basin
# found; chasing only the second never refines anything. An acquisition function is a
# specific answer to how to trade them off, and the three on Kuchařík's slides are the three
# standard ones.
#
# **Probability of improvement.** The chance this point beats the best seen so far:
#
# $$\text{PI}(x) = \Phi\!\left(\frac{f_{\min} - \mu(x)}{\sigma(x)}\right)$$
#
# It asks *whether* there is an improvement, never *how large*. A point whose mean is barely
# below $f_{\min}$ with tiny variance scores almost 1, so PI **prefers exploitation** — which
# §7a measures costing it the global optimum.
#
# **Expected improvement.** The improvement, weighted by its probability:
#
# $$\text{EI}(x) = (f_{\min} - \mu)\,\Phi(Z) + \sigma\,\phi(Z),
# \qquad Z = \frac{f_{\min} - \mu}{\sigma}$$
#
# The two terms are the trade-off written out: the first rewards a low mean, the second
# rewards a large $\sigma$. It balances them with no tuning parameter, which is why it is the
# default in practice.
#
# **Lower confidence bound.** Pure optimism:
#
# $$\text{LCB}(x) = \mu(x) - \kappa\,\sigma(x)$$
#
# minimised — go wherever the plausible best value is lowest. $\kappa$ is an explicit
# exploration dial: $\kappa = 0$ is pure greed, large $\kappa$ is near-pure exploration.
# (With the sign flipped it is UCB, for maximisation.)
#
# All three have a tunable parameter in their general form — EI and PI take a margin $\xi$,
# usually left at zero. Raising any of them increases exploration, and it can be annealed
# during a run: explore early, exploit late.
#
# ### Why a GP and not a neural network
#
# The surrogate must supply a **calibrated** uncertainty, not just a prediction. Notebook `25`
# §6 measured the GP's predicted standard deviation correlating with its actual error at
# 0.993; notebook `22` had no such quantity to offer at all. Everything in §2 is built on
# $\sigma(x)$ meaning something, and that is a short list of models.
#
# A second reason: a GP works from five data points. A network does not.
#
# ### What it costs
#
# Each iteration refits the GP and then searches the acquisition surface, which together
# cost tens of milliseconds at these sizes (§8 measures it). That is irrelevant when one
# objective evaluation takes minutes, and it is the whole precondition for the method: BO is
# only ever worth it where the objective dominates. Past a few hundred evaluations the
# surrogate's cubic term takes over and a GA (`24`) is the better tool.

# %% [markdown]
# ## 3. The core algorithm
#
# ```python
# X = rng.uniform(lo, hi, (n_init, d))
# y = objective(X)
#
# for it in range(n_iter):
#     y_scaled = (y - y.mean()) / y.std()              # the GP has unit prior variance
#     cand     = rng.uniform(lo, hi, (n_candidates, d))
#     mu, var  = gp_posterior(X, y_scaled, cand, length_scale=ell)
#     score    = acq_fn(mu, np.sqrt(var), y_scaled.min())
#     x_next   = cand[np.argmax(score)]
#
#     X = np.vstack([X, x_next])
#     y = np.append(y, objective(x_next[None, :]))      # the one expensive call
# ```
#
# Two details that are not optional. The objective is **standardised** each iteration,
# because a GP with unit prior variance cannot represent data of magnitude $10^6$. And the
# length scale is **re-selected** by maximising the log marginal likelihood (`25` §8) as data
# arrives — §7b shows a fixed guess costing a factor of twelve.
#
# ## 4. Minimal example: watching it decide

# %%
def wiggle(X):
    """A cheap stand-in for an expensive function: one global minimum, one local."""
    x = np.atleast_2d(X)[:, 0]
    return np.sin(3.0 * x) + x ** 2 - 0.7 * x


BOUNDS_1D = [(-2.0, 2.0)]
x_fine = np.linspace(-2.0, 2.0, 2001)
f_fine = wiggle(x_fine.reshape(-1, 1))
X_OPT, F_OPT = x_fine[np.argmin(f_fine)], f_fine.min()
print(f"true minimum: f = {F_OPT:.5f} at x = {X_OPT:+.4f}")

result = bayes_optimise(wiggle, BOUNDS_1D, n_init=4, n_iter=10, acquisition="ei",
                        tune_every=4, seed=1)
print(f"after {result.n_eval} evaluations: f = {result.fun:+.5f} at x = {result.x[0]:+.4f}"
      f"   (error {abs(result.fun - F_OPT):.2e})")

fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
for col, n_iter in enumerate((2, 10)):
    r = bayes_optimise(wiggle, BOUNDS_1D, n_init=4, n_iter=n_iter, acquisition="ei",
                       tune_every=4, seed=1)
    xs, mu, sd, score = surrogate_surface(r, BOUNDS_1D, acquisition="ei",
                                          length_scale=r.history["length_scale"][-1])
    top = axes[0, col]
    top.plot(x_fine, f_fine, "k-", lw=2.5, alpha=0.3, label="true objective")
    top.fill_between(xs, mu - 2 * sd, mu + 2 * sd, alpha=0.2, color="C0",
                     label=r"GP $\pm 2\sigma$")
    top.plot(xs, mu, "C0-", lw=1.3, label="GP mean")
    top.plot(r.X[:4, 0], r.y[:4], "ks", ms=6, label="initial points")
    top.plot(r.X[4:, 0], r.y[4:], "ro", ms=6, label="chosen by BO")
    top.axvline(X_OPT, color="g", ls=":", lw=1.2, label="true optimum")
    top.set(title=f"after {r.n_eval} evaluations", ylim=(-1.5, 6))
    bot = axes[1, col]
    bot.plot(xs, score, "C2-", lw=1.4)
    bot.axvline(xs[int(np.argmax(score))], color="C3", ls="--", lw=1.2,
                label="next evaluation")
    bot.set(xlabel="x", ylabel="expected improvement")
    bot.legend(fontsize=8)
axes[0, 0].legend(fontsize=7, loc="upper center")
fig.suptitle("The surrogate and the acquisition function, early and late")
fig.tight_layout()
plt.show()

# %% [markdown]
# The lower panels are the mechanism. Early on, expected improvement is large across most of
# the domain — the GP is uncertain everywhere, so almost anywhere might help. By the tenth
# iteration it has collapsed to a narrow spike at the optimum and is essentially zero
# elsewhere: the surrogate is now confident that nothing else can beat what has been found.
#
# **The acquisition function going to zero is the convergence criterion**, and it is the only
# one in this collection that comes with a probabilistic meaning. Notebook `24` §7d had
# nothing comparable.
#
# ## 5. The comparison: 25 evaluations, four methods
#
# The GA gets the same budget as everyone else — a population of 5 for 4 generations, which
# is all 25 evaluations buys.

# %%
print("25 objective evaluations total; median of 5 seeds")
print(f"{'function':10s} {'d':>2s} {'BO (EI)':>11s} {'BO (LCB)':>11s} {'BO (PI)':>11s} "
      f"{'random':>11s} {'GA':>11s}")
for name in ("sphere", "rastrigin", "ackley"):
    fn = TEST_FUNCTIONS[name]
    for d in (1, 2, 5):
        bounds = [(-5.12, 5.12)] * d
        row = [np.median([bayes_optimise(fn, bounds, n_init=5, n_iter=20, acquisition=acq,
                                         tune_every=5, seed=s).fun for s in range(5)])
               for acq in ("ei", "lcb", "pi")]
        rand = np.median([random_search(fn, bounds, n_eval=25, seed=s).fun
                          for s in range(5)])
        ga = np.median([genetic_minimise(fn, bounds, pop_size=5, generations=4,
                                         seed=s).fun for s in range(5)])
        print(f"{name:10s} {d:2d} " + " ".join(f"{v:11.4e}" for v in row)
              + f" {rand:11.4e} {ga:11.4e}")

# %% [markdown]
# At $d = 1$ and $d = 2$ it is not close:
#
# - **sphere, $d=1$**: BO-EI $8.0\times10^{-8}$ against random $1.5\times10^{-2}$ and the GA
#   $1.4\times10^{-2}$ — **five orders of magnitude** on the same 25 calls.
# - **sphere, $d=2$**: $7.5\times10^{-5}$ against 1.27 and 1.44.
# - **ackley, $d=1$**: $1.8\times10^{-2}$ against 1.13 — a factor of 60.
#
# Note the GA and random search are **indistinguishable** at this budget. A GA with 25
# evaluations has barely finished initialising; everything that makes it good in notebook
# `24` needs generations it does not get. The two methods are not competitors — they occupy
# different budget regimes, and the boundary is around a few hundred evaluations.
#
# By $d = 5$ the picture changes: on Rastrigin, BO-EI scores 52.2 where random scores 50.2 —
# **BO is worse than random**. §7c pins that down.
#
# ## 6. Convergence against budget

# %%
fn_ackley = TEST_FUNCTIONS["ackley"]
bounds_2d = [(-5.12, 5.12)] * 2
print("Ackley, d = 2, median of 7 seeds")
print(f"{'budget':>7s} {'BO (EI)':>11s} {'random':>11s} {'ratio':>8s}")
budgets = (10, 15, 25, 40, 60, 100)
bo_curve, rand_curve = [], []
for budget in budgets:
    bo = np.median([bayes_optimise(fn_ackley, bounds_2d, n_init=5, n_iter=budget - 5,
                                   acquisition="ei", tune_every=5, seed=s).fun
                    for s in range(7)])
    rand = np.median([random_search(fn_ackley, bounds_2d, n_eval=budget, seed=s).fun
                      for s in range(7)])
    bo_curve.append(bo)
    rand_curve.append(rand)
    print(f"{budget:7d} {bo:11.4e} {rand:11.4e} {rand / max(bo, 1e-300):8.1f}x")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
axes[0].loglog(budgets, bo_curve, "o-", label="Bayesian optimisation (EI)")
axes[0].loglog(budgets, rand_curve, "s-", label="random search")
axes[0].set(xlabel="objective evaluations", ylabel="best value found",
            title="Ackley, d = 2")
axes[0].legend(fontsize=8)
for acq, colour in (("ei", "C0"), ("lcb", "C1"), ("pi", "C2")):
    runs = [bayes_optimise(fn_ackley, bounds_2d, n_init=5, n_iter=45, acquisition=acq,
                           tune_every=5, seed=s) for s in range(5)]
    curves = np.array([np.minimum.accumulate(r.y) for r in runs])
    axes[1].semilogy(np.arange(1, curves.shape[1] + 1), np.median(curves, axis=0),
                     colour, lw=1.4, label=acq.upper())
axes[1].set(xlabel="objective evaluations", ylabel="best so far",
            title="the three acquisition functions")
axes[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# The advantage **grows with budget**, from 1.2× at 10 evaluations to 25.9× at 100. That
# ordering is worth understanding: at 10 evaluations BO has five initial points plus five
# informed ones, and a GP built on five points in 2D knows almost nothing — so it is barely
# better than guessing. The surrogate has to become good before it can pay for itself.
#
# The practical consequence: **do not judge BO on its first few iterations.** Its advantage is
# in the regime where you have enough points to model the function but far too few to search
# it.
#
# ## 7. Failure modes
#
# ### 7a. Probability of improvement converges to the wrong basin
#
# A deliberate trap: a wide shallow decoy basin at $x = -1.5$ and a narrow deep well at
# $x = +1.6$. The decoy is easy to find and the well is easy to miss.

# %%
def trap(X):
    x = np.atleast_2d(X)[:, 0]
    return (-0.6 * np.exp(-((x + 1.5) / 0.8) ** 2)
            - 1.0 * np.exp(-((x - 1.6) / 0.18) ** 2) + 0.02 * x ** 2)


BOUNDS_TRAP = [(-3.0, 3.0)]
xt = np.linspace(-3.0, 3.0, 4001)
ft = trap(xt.reshape(-1, 1))
x_opt_trap = xt[np.argmin(ft)]
print(f"global minimum  f = {ft.min():.4f} at x = {x_opt_trap:+.3f}")
print(f"decoy basin     f = {float(trap(np.array([[-1.5]]))[0]):.4f} at x = -1.500")
print(f"\n{'acquisition':>12s} {'median best':>13s} {'found global':>14s} "
      f"{'mean sample spread':>20s}")
for acq in ("ei", "lcb", "pi"):
    bests, hits, spreads = [], 0, []
    for s in range(10):
        r = bayes_optimise(trap, BOUNDS_TRAP, n_init=4, n_iter=21, acquisition=acq,
                           tune_every=4, seed=s)
        bests.append(r.fun)
        spreads.append(float(np.array(r.history["chosen"]).ravel().std()))
        hits += abs(r.x[0] - x_opt_trap) < 0.25
    print(f"{acq.upper():>12s} {np.median(bests):13.5f} {f'{hits}/10':>14s} "
          f"{np.mean(spreads):20.3f}")

fig, ax = plt.subplots(figsize=(7.5, 4.3))
ax.plot(xt, ft, "k-", lw=2, alpha=0.4, label="objective")
for acq, colour, offset in (("ei", "C0", 0.06), ("lcb", "C1", 0.12), ("pi", "C2", 0.18)):
    r = bayes_optimise(trap, BOUNDS_TRAP, n_init=4, n_iter=21, acquisition=acq,
                       tune_every=4, seed=0)
    pts = np.array(r.history["chosen"]).ravel()
    ax.plot(pts, np.full_like(pts, ft.min() - offset), "|", color=colour, ms=12,
            label=f"{acq.upper()} sampled here")
ax.axvline(x_opt_trap, color="g", ls=":", lw=1.2)
ax.set(xlabel="x", ylabel="f", title="where each acquisition function spends its budget")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# **PI's median result is $-0.556$, which is the decoy basin's value of $-0.555$ to three
# decimals.** It finds the easy basin, becomes confident there is an improvement available
# nearby, and spends the rest of its budget refining it. Its sample spread is 0.70 against
# EI's 1.36 — half the exploration — and it reaches the global optimum in 4 runs out of 10.
#
# EI and LCB both median $-0.752$ and find the global well in 5 of 10. Note that even they
# fail half the time: a well 0.18 wide in a domain of width 6 is genuinely hard to find in
# 25 evaluations, and no acquisition function changes that.
#
# This is exactly the behaviour the slides describe — PI *"upřednostňuje exploataci před
# explorací"*, prefers exploitation over exploration — and the mechanism is visible in the
# formula: $\Phi$ saturates, so a near-certain tiny improvement outscores an uncertain large
# one.
#
# ### 7b. The surrogate's length scale matters more than the acquisition function

# %%
print("Ackley, d = 2, 30 evaluations, median of 7 seeds")
print(f"{'GP length scale':>17s} {'median best':>13s}")
for ell in (0.05, 0.2, 1.0, 2.0, 5.0, 20.0):
    v = np.median([bayes_optimise(fn_ackley, bounds_2d, n_init=5, n_iter=25,
                                  acquisition="ei", length_scale=ell, tune_every=0,
                                  seed=s).fun for s in range(7)])
    print(f"{ell:17.2f} {v:13.4f}")
v = np.median([bayes_optimise(fn_ackley, bounds_2d, n_init=5, n_iter=25, acquisition="ei",
                              tune_every=5, seed=s).fun for s in range(7)])
print(f"{'tuned by the LML':>17s} {v:13.4f}")

# %% [markdown]
# A fixed length scale of 0.05 gives 5.38; 1.0 gives 0.546; 20.0 gives 2.62 — a factor of
# **twelve** between the best and worst guesses, which is larger than the spread between
# acquisition functions in §5. Too short and the GP sees no structure and BO degenerates
# into random search; too long and it cannot represent the function's ripple at all.
#
# Re-selecting the length scale from the log marginal likelihood every five iterations gives
# **0.452 — better than every fixed value tried**, with nothing to choose by hand. This is the
# same mechanism as notebook `25` §8, and it is the single most valuable implementation
# detail in this notebook.
#
# ### 7c. Dimension

# %%
print("Ackley, 30 evaluations, median of 7 seeds")
print(f"{'d':>3s} {'BO (EI)':>11s} {'random':>11s} {'ratio':>8s}")
for d in (1, 2, 3, 5, 8, 12):
    bounds_d = [(-5.12, 5.12)] * d
    bo = np.median([bayes_optimise(fn_ackley, bounds_d, n_init=5, n_iter=25,
                                   acquisition="ei", tune_every=5, seed=s).fun
                    for s in range(7)])
    rand = np.median([random_search(fn_ackley, bounds_d, n_eval=30, seed=s).fun
                      for s in range(7)])
    print(f"{d:3d} {bo:11.4f} {rand:11.4f} {rand / max(bo, 1e-300):8.2f}x")

# %% [markdown]
# The advantage decays monotonically: **57× at $d=1$, 8.4× at $d=2$, 2.7× at $d=3$, and
# 1.4× at $d=12$.** By twelve dimensions BO is barely distinguishable from guessing.
#
# The cause is the surrogate, not the acquisition function. Thirty points in a
# twelve-dimensional box are $30^{1/12} \approx 1.3$ points per axis — the GP has no basis on
# which to interpolate, and a surrogate that knows nothing produces an acquisition function
# that is essentially flat. The curse of dimensionality bites the *model*, and everything
# downstream inherits it.
#
# This is why Bayesian optimisation is the standard tool for hyperparameter tuning, where
# $d \sim 5$–10, and is not used for shape optimisation with hundreds of design variables.
# The modern remedies — additive kernels, learned low-dimensional embeddings, trust regions —
# all amount to asserting extra structure so the surrogate has less to learn.
#
# ### 7d. It inherits every one of notebook `25`'s problems
#
# BO is a GP plus a decision rule, so every failure mode of `25` §7 is still present and now
# harder to notice:
#
# - **Ill-conditioning** (`25` §7a). BO deliberately clusters evaluations near the optimum,
#   which means near-duplicate points, which is exactly what makes the Gram matrix singular.
#   The nugget is not optional here, it is structural.
# - **Noise-free assumption.** With `noise` set small, the GP interpolates the observations
#   exactly. If the objective is a stochastic simulation — a Monte Carlo run from `08`, say —
#   that is wrong, and the surrogate will chase noise. The nugget has to be set to the
#   objective's actual variance.
# - **No extrapolation** (`25` §7c). BO will not propose anything outside the box you gave
#   it, and reverts to the prior mean at the edges. The bounds are a hard modelling choice.
# - **Stationarity.** One length scale for the whole domain. A function that is smooth in one
#   region and rough in another is modelled badly in both.

# %% [markdown]
# ## 8. Cost and comparison

# %%
import time

print(f"{'evaluations':>12s} {'GP refit + acquisition':>24s}")
for n in (10, 25, 50, 100, 200):
    t0 = time.perf_counter()
    bayes_optimise(fn_ackley, bounds_2d, n_init=n, n_iter=1, acquisition="ei",
                   tune_every=0, seed=0)
    dt = time.perf_counter() - t0
    print(f"{n:12d} {dt * 1e3:21.2f} ms")

# %% [markdown]
# The refit is nominally $\mathcal{O}(n^3)$ and in practice the measurement is **flat** —
# 24 ms at 10 evaluations, 31 ms at 200. The Cholesky factorisation of a $200\times200$
# matrix is microseconds; what actually costs 25 ms is evaluating the GP posterior at the
# 2,000 candidate points, which is $\mathcal{O}(n_{\text{cand}} \cdot n)$. The cubic term
# does not begin to dominate until $n \sim 10^3$, which is well past where BO is the right
# tool anyway.
#
# Either way the surrogate costs tens of milliseconds and the objective costs minutes to
# days, so none of it matters. That ratio *is* the method's precondition: if your objective
# is cheaper than 25 ms per call, Bayesian optimisation is pure overhead and notebook `24`'s
# genetic algorithm will beat it on wall-clock time while losing on evaluation count.
#
# | | grid search | random search | GA (`24`) | **Bayesian optimisation** |
# |---|---|---|---|---|
# | Evaluations needed | $k^d$ | many | $10^3$–$10^5$ | **$10$–$10^2$** |
# | Uses past evaluations | no | **no** | through the population | **through a model** |
# | Needs a gradient | no | no | no | no |
# | Handles noise | poorly | poorly | moderately | **yes, via the nugget** |
# | Parallelises | **trivially** | **trivially** | **by generation** | poorly — it is sequential |
# | Dimension limit | $d \lesssim 4$ | any | $d \lesssim 100$ | **$d \lesssim 20$** |
# | Cost per iteration | nothing | nothing | nothing | ~25 ms here; see below |
# | Convergence signal | none | none | none | **acquisition $\to 0$** |
#
# The two rows that decide between BO and a GA are *evaluations needed* and *parallelises*.
# BO is sequential by construction — it chooses the next point *because* of the last answer —
# so on a cluster where 64 evaluations can run at once, a GA's generation structure may win
# on wall-clock time even while losing badly on total evaluations. (Batch BO exists and is an
# active research area precisely because of this.)
#
# **A decision rule for the whole of Part 5.** How expensive is one evaluation?
#
# - **Microseconds** — you have a gradient, or can get one. Use notebook `22`'s optimisers,
#   or a classical method from `12`–`21` if the problem is actually an equation.
# - **Milliseconds to seconds**, no gradient, rugged — the genetic algorithm of `24`.
# - **Minutes to days** — Bayesian optimisation. Twenty evaluations is a realistic budget and
#   nothing else works there.
# - **You only have data, and want the equation** — SINDy, `23` §8.
#
# ### Where this sits in the collection
#
# This notebook's surrogate is a GP over an abstract box. In laser-plasma work the box is a
# set of target design parameters and the objective is a full ALE simulation from notebooks
# `18`–`21` — days of computer time per point, which is exactly the regime above. The chain
# runs: `25` supplies the surrogate and its uncertainty, `26` supplies the decision rule, and
# `16`–`21` supply the expensive function being optimised. That is the whole reason the
# course puts kriging and Gaussian processes after the hydrodynamics rather than before.

# %% [markdown]
# ## 9. Exercises
#
# 1. §7a found all three acquisition functions failing about half the time on the trap. Add a
#    **margin** $\xi$ to EI and anneal it from large to zero over the run — explore early,
#    exploit late. Does the 5/10 success rate improve, and at what cost to the median?
# 2. Implement **batch** BO: at each iteration pick four points rather than one, using the
#    trick of pretending the first pick returned its posterior mean before choosing the
#    second ("constant liar"). Compare against sequential BO at equal *total* evaluations and
#    at equal *iterations*.
# 3. BO on something real from this collection: optimise the artificial viscosity coefficient
#    and Courant number of notebook `18` to minimise the Sod $L_1$ error, treating each run
#    as the expensive objective. Does it find the $q \times 0.5$ optimum that `18` §7b found
#    by sweeping, and in how many runs?
# 4. §7d warns that BO interpolates noise. Add Gaussian noise of known variance $\sigma^2_n$
#    to the Ackley objective and compare three strategies: `noise` left at $10^{-6}$,
#    `noise` set to $\sigma^2_n$, and averaging three evaluations per point. Which gives the
#    best true objective value per *call*?
#
# ## 10. References
#
# - Klimo, *Počítačová fyzika 1*, lecture 11 (`refs/2025/lekce11.pptx`) — Gaussian processes
#   as the basis for Bayesian optimisation, the three acquisition functions, and the
#   exploration/exploitation discussion this notebook follows.
# - Jones, Schonlau, Welch, *Efficient global optimization of expensive black-box functions*,
#   J. Global Optimization 13 (1998) 455 — EGO, and expected improvement as it is used here.
# - Mockus, Tiesis, Zilinskas, *The application of Bayesian methods for seeking the extremum*,
#   in *Towards Global Optimisation 2* (1978) 117 — the original formulation, and PI.
# - Srinivas, Krause, Kakade, Seeger, *Gaussian process optimization in the bandit setting*,
#   ICML 2010 — GP-UCB/LCB and the regret bound that fixes $\kappa$.
# - Shahriari, Swersky, Wang, Adams, de Freitas, *Taking the human out of the loop: a review
#   of Bayesian optimization*, Proc. IEEE 104 (2016) 148 — the standard survey; §7b and §7c
#   in detail.
# - Frazier, *A tutorial on Bayesian optimization*, arXiv:1807.02811 (2018) — the clearest
#   derivation of EI.
# - Rasmussen, Williams, *Gaussian Processes for Machine Learning*, MIT Press 2006 — the
#   surrogate, via notebook `25`.
# - Humbird et al., *Machine Learning Guided Discovery and Design for Inertial Confinement
#   Fusion*, LLNL — the application the slides link to, and the regime of §8.
# - Implementation: `shared/cfphys/ml/bayesopt.py`.
