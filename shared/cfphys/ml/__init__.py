from .nn import (ACTIVATIONS, LOSSES, OPTIMISERS, Adam, MLP, Momentum, SGD,
                 binary_cross_entropy, gradient_check, mse, perceptron_fit, train)
from .ga import (GAResult, SELECTORS, TEST_FUNCTIONS, ackley, genetic_minimise, rastrigin,
                 roulette_select, simulated_annealing, sphere, tournament_select)
from .expert import Rule, forward_chain
from .bayesopt import (ACQUISITIONS, BOResult, bayes_optimise, expected_improvement,
                       lower_confidence_bound, probability_of_improvement, random_search,
                       surrogate_surface)
from .kriging import (KERNELS, as_points, VARIOGRAMS, experimental_variogram, exponential,
                      fit_variogram, gaussian_model, gp_posterior, gp_prior_samples, idw,
                      log_marginal_likelihood, matern52, ordinary_kriging,
                      pairwise_distances, rbf_kernel, simple_kriging, spherical)
from .sindy import (finite_difference_derivative, format_equations, polynomial_library,
                    sparsity, stlsq)

__all__ = ["ACTIVATIONS", "LOSSES", "OPTIMISERS", "Adam", "MLP", "Momentum", "SGD",
           "binary_cross_entropy", "gradient_check", "mse", "perceptron_fit", "train",
           "finite_difference_derivative", "format_equations", "polynomial_library",
           "sparsity", "stlsq",
           "GAResult", "SELECTORS", "TEST_FUNCTIONS", "ackley", "genetic_minimise",
           "rastrigin", "roulette_select", "simulated_annealing", "sphere",
           "tournament_select", "Rule", "forward_chain",
           "KERNELS", "as_points", "VARIOGRAMS", "experimental_variogram", "exponential",
           "fit_variogram", "gaussian_model", "gp_posterior", "gp_prior_samples", "idw",
           "log_marginal_likelihood", "matern52", "ordinary_kriging",
           "pairwise_distances", "rbf_kernel", "simple_kriging", "spherical",
           "ACQUISITIONS", "BOResult", "bayes_optimise", "expected_improvement",
           "lower_confidence_bound", "probability_of_improvement", "random_search",
           "surrogate_surface"]

# cfphys.ml.pinn is NOT imported here: it needs torch, which is the optional `ml` extra.
# Import it explicitly with `from cfphys.ml.pinn import ...`.
