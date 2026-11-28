"""Genetic algorithms: optimisation by selection, recombination and mutation.

A GA keeps a population of candidate solutions and improves it by breeding the better
ones. It needs no gradient, no continuity and no structure at all beyond the ability to
score a candidate - which is exactly the situation where every method in notebooks
12-21 is unavailable.

The price is paid in function evaluations, and notebook 24 measures it against both a
gradient method and simulated annealing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Standard multimodal test functions. Each has its global minimum at the origin, value 0.
def rastrigin(x: np.ndarray) -> np.ndarray:
    """Rastrigin: a parabola with a cosine ripple, so ~10^d local minima in d dimensions."""
    x = np.atleast_2d(x)
    return 10.0 * x.shape[1] + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x), axis=1)


def sphere(x: np.ndarray) -> np.ndarray:
    """The easy case: convex, smooth, one minimum. Included to show where a GA loses."""
    return np.sum(np.atleast_2d(x) ** 2, axis=1)


def ackley(x: np.ndarray) -> np.ndarray:
    """Nearly flat far from the origin, with a narrow deep well at it."""
    x = np.atleast_2d(x)
    d = x.shape[1]
    return (-20.0 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2, axis=1) / d))
            - np.exp(np.sum(np.cos(2.0 * np.pi * x), axis=1) / d) + 20.0 + np.e)


TEST_FUNCTIONS = {"sphere": sphere, "rastrigin": rastrigin, "ackley": ackley}


# --------------------------------------------------------------------------------------
# Selection: who gets to breed.

def tournament_select(fitness: np.ndarray, n: int, k: int = 3, rng=None) -> np.ndarray:
    """Pick the best of k random candidates, n times. Scale-free and the usual default."""
    rng = rng or np.random.default_rng()
    picks = rng.integers(0, len(fitness), size=(n, k))
    return picks[np.arange(n), np.argmin(fitness[picks], axis=1)]


def roulette_select(fitness: np.ndarray, n: int, rng=None) -> np.ndarray:
    """Probability proportional to rank-transformed fitness.

    Using the raw objective would make selection pressure depend on its units and offset;
    ranking removes that, which is why a bare fitness-proportional GA is fragile.
    """
    rng = rng or np.random.default_rng()
    ranks = np.empty(len(fitness))
    ranks[np.argsort(fitness)] = np.arange(len(fitness), 0, -1)
    return rng.choice(len(fitness), size=n, p=ranks / ranks.sum())


SELECTORS = {"tournament": tournament_select, "roulette": roulette_select}


# --------------------------------------------------------------------------------------

@dataclass
class GAResult:
    x: np.ndarray
    fun: float
    n_eval: int
    history: dict = field(default_factory=dict)


def genetic_minimise(objective, bounds, pop_size: int = 50, generations: int = 200,
                     p_crossover: float = 0.9, p_mutate: float = 0.1,
                     sigma_mutate: float = 0.2, elite: int = 2,
                     selector: str = "tournament", seed: int = 0,
                     blend_alpha: float = 0.5):
    """Minimise a vectorised objective over a box, by a real-coded GA.

    - **crossover** is BLX-alpha: a child is sampled from the interval its parents span,
      widened by alpha. For real parameters this works much better than bit-string
      crossover, which imposes an arbitrary binary encoding on a continuous space.
    - **mutation** is Gaussian, scaled by the box width.
    - **elitism** copies the best `elite` individuals through unchanged, which guarantees
      the best-so-far never gets worse.
    """
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(bounds, dtype=float).T
    d = len(lo)
    width = hi - lo
    pop = rng.uniform(lo, hi, size=(pop_size, d))
    fit = objective(pop)
    n_eval = pop_size
    select = SELECTORS[selector]
    history = {"generation": [], "best": [], "mean": [], "diversity": []}

    for gen in range(generations):
        order = np.argsort(fit)
        children = [pop[order[:elite]]] if elite else []
        n_children = pop_size - elite
        parents = select(fit, 2 * n_children, rng=rng)
        pa, pb = pop[parents[:n_children]], pop[parents[n_children:]]

        # BLX-alpha crossover, applied to a random subset of the pairs
        span = np.abs(pa - pb)
        low = np.minimum(pa, pb) - blend_alpha * span
        high = np.maximum(pa, pb) + blend_alpha * span
        kids = rng.uniform(low, high)
        kids = np.where(rng.random((n_children, 1)) < p_crossover, kids, pa)

        # Gaussian mutation
        mask = rng.random((n_children, d)) < p_mutate
        kids = kids + mask * rng.normal(0.0, sigma_mutate, (n_children, d)) * width
        kids = np.clip(kids, lo, hi)

        children.append(kids)
        pop = np.vstack(children)
        fit = objective(pop)
        n_eval += n_children

        history["generation"].append(gen)
        history["best"].append(float(fit.min()))
        history["mean"].append(float(fit.mean()))
        history["diversity"].append(float(np.mean(np.std(pop, axis=0) / width)))

    best = int(np.argmin(fit))
    return GAResult(x=pop[best].copy(), fun=float(fit[best]), n_eval=n_eval,
                    history=history)


def simulated_annealing(objective, bounds, steps: int = 10000, t0: float = 10.0,
                        t_end: float = 1e-3, sigma: float = 0.1, seed: int = 0):
    """Metropolis with a cooling temperature - notebook 09's algorithm, used as an optimiser.

    Included so notebook 24 can compare a population method against a single-walker one on
    identical problems and an identical evaluation budget.
    """
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(bounds, dtype=float).T
    width = hi - lo
    x = rng.uniform(lo, hi)
    f = float(objective(x[None, :])[0])
    best_x, best_f = x.copy(), f
    history = {"step": [], "best": [], "current": [], "temperature": []}
    for k in range(steps):
        temp = t0 * (t_end / t0) ** (k / max(steps - 1, 1))      # geometric cooling
        trial = np.clip(x + rng.normal(0.0, sigma, len(x)) * width, lo, hi)
        f_trial = float(objective(trial[None, :])[0])
        if f_trial < f or rng.random() < np.exp(-(f_trial - f) / max(temp, 1e-300)):
            x, f = trial, f_trial
            if f < best_f:
                best_x, best_f = x.copy(), f
        if k % max(steps // 200, 1) == 0:
            history["step"].append(k)
            history["best"].append(best_f)
            history["current"].append(f)
            history["temperature"].append(temp)
    return GAResult(x=best_x, fun=best_f, n_eval=steps + 1, history=history)
