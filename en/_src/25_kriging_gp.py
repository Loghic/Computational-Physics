# %% [markdown]
# # 25 — Kriging and Gaussian processes
#
# **What this is for.** Interpolation that reports its own uncertainty.
#
# Every method so far returns a number. Notebook `01` interpolated with splines, `14` with
# finite element basis functions, `22`–`23` with networks — and none of them says how much to
# trust the answer at a point far from any data. Kriging does, and that single extra output
# is what makes the Bayesian optimisation of notebook `26` possible.
#
# The method was invented twice. **Kriging** came from mining geostatistics: Danie Krige
# found in the 1950s that ordinary statistics worked badly on spatial gold-assay data, and
# Georges Matheron formalised it in the 1960s, introducing *regionalised variables*, the
# *variogram* and the name. **Gaussian process regression** arrived from machine learning
# decades later, built on kernels instead of variograms. §8 verifies numerically that they
# are the same algorithm — agreement to $4\times10^{-14}$.
#
# Two measurements worth reading the notebook for: §5 shows inverse distance weighting
# producing **identical weights** for two datasets with completely different spatial
# structure, while kriging adapts; and §6 finds a correlation of **0.993** between kriging's
# predicted standard deviation and its actual error.
#
# **Read before:** `01_math_toolkit` §4 (interpolation), `08_monte_carlo_sampling` §2
# (sampling from a distribution), `02_mechanics_statphys` §6 (Gaussian distributions).
# **Next:** `26_bayesian_optimisation` uses the uncertainty of §6 to decide where to measure.

# %%
import numpy as np
import matplotlib.pyplot as plt

from cfphys.ml import (as_points, experimental_variogram, fit_variogram, gp_posterior,
                       gp_prior_samples, idw, log_marginal_likelihood, ordinary_kriging,
                       pairwise_distances, rbf_kernel, simple_kriging, VARIOGRAMS)
from cfphys.util import use_style

use_style()

# %% [markdown]
# ## 2. Theory
#
# ### Regionalised variables
#
# The founding assumption, Matheron's term: a quantity varies in space, and **values at
# nearby points are more similar than values at distant ones**. That is not a theorem — it is
# a modelling hypothesis, and it is the only thing that makes spatial interpolation possible
# at all. Kriging's contribution is to *quantify* it rather than assume a form for it.
#
# ### The variogram
#
# The **semivariogram** is the average dissimilarity of values a distance $h$ apart:
#
# $$\gamma(h) = \frac{1}{2}\,\mathbb{E}\left[(Z(x) - Z(x+h))^2\right]$$
#
# estimated from data by binning all point pairs by separation. It typically rises from near
# zero at $h = 0$ to a plateau, and its three parameters are the vocabulary of the subject:
#
# | Parameter | Meaning |
# |---|---|
# | **nugget** | the limit as $h \to 0^+$; measurement noise, or variation below the sampling scale |
# | **sill** | the plateau; the total variance of the field |
# | **range** | the separation at which the sill is reached; beyond it, points are uncorrelated |
#
# Note $\gamma(0) = 0$ exactly, by definition, while $\lim_{h\to 0^+}\gamma(h) =$ nugget.
# That discontinuity at the origin is not a technicality — §7a shows it is the only thing
# keeping the kriging system invertible.
#
# The experimental variogram is noisy, especially at large lag where few pairs contribute, so
# a **model** is fitted to it:
#
# $$\gamma_{\text{sph}}(h) = n + (s-n)\left(\tfrac{3}{2}\tfrac{h}{a}
# - \tfrac{1}{2}\tfrac{h^3}{a^3}\right),\quad
# \gamma_{\text{exp}}(h) = n + (s-n)\left(1 - e^{-h/a}\right),\quad
# \gamma_{\text{gau}}(h) = n + (s-n)\left(1 - e^{-h^2/a^2}\right)$$
#
# Spherical reaches its sill exactly at $h = a$; exponential and Gaussian approach it
# asymptotically. The Gaussian model is parabolic at the origin and so implies a very smooth
# field — which is also why it is the worst conditioned (§7a).
#
# ### Inverse distance weighting, and why it is not enough
#
# $$\hat Z(x_0) = \frac{\sum_i w_i Z(x_i)}{\sum_i w_i},
# \qquad w_i = \frac{1}{d_i^{\,p}}$$
#
# The weights depend on **distance alone**. Two datasets with identical sample positions get
# identical weights, however differently their values are spatially correlated. IDW also
# assumes isotropy implicitly, provides no uncertainty, and has no statistical model to be
# right or wrong about. §5 measures the first of those.
#
# ### Ordinary kriging
#
# Kriging instead chooses the weights to make the estimator **BLUE** — the best linear
# unbiased estimator:
#
# - **unbiased**: $\sum_i w_i = 1$, so the estimate is correct for any constant mean;
# - **best**: among all such weightings, the one minimising the estimation variance.
#
# Minimising the variance subject to the constraint, with a Lagrange multiplier $\mu$, gives
# a bordered linear system:
#
# $$\begin{pmatrix}
# \gamma(x_i, x_j) & \mathbf{1}\\
# \mathbf{1}^\top & 0
# \end{pmatrix}
# \begin{pmatrix}\mathbf{w}\\ \mu\end{pmatrix}
# = \begin{pmatrix}\gamma(x_i, x_0)\\ 1\end{pmatrix},
# \qquad
# \sigma^2_{\text{OK}}(x_0) = \sum_i w_i\,\gamma(x_i, x_0) + \mu$$
#
# The matrix depends only on the sample positions, so it is factorised once and reused for
# every query point. The right-hand side — and therefore the weights — depends on where you
# are asking, which is the essential difference from a fixed-stencil interpolant.
#
# **Simple kriging** is the variant with a *known* mean: no constraint, no multiplier,
# covariances instead of variograms. It is the one that matches a zero-mean Gaussian process
# exactly (§8), and the distinction between the two is easy to miss and shows up immediately
# when extrapolating.
#
# ### The Gaussian process view
#
# Start from a multivariate Gaussian. Two facts about it are all that is needed:
#
# **Marginalisation.** Ignoring some components of a Gaussian leaves a Gaussian, with the
# corresponding sub-vector of means and sub-block of the covariance. So a GP over a
# continuum can be handled by looking at any finite subset of points.
#
# **Conditioning.** *Fixing* some components to observed values also leaves a Gaussian. With
# $\begin{pmatrix}\mathbf{y}_1\\ \mathbf{y}_2\end{pmatrix} \sim
# \mathcal{N}\!\left(\begin{pmatrix}\boldsymbol\mu_1\\ \boldsymbol\mu_2\end{pmatrix},
# \begin{pmatrix}\Sigma_{11} & \Sigma_{12}\\ \Sigma_{21} & \Sigma_{22}\end{pmatrix}\right)$:
#
# $$\boldsymbol\mu_{2|1} = \boldsymbol\mu_2 + \Sigma_{21}\Sigma_{11}^{-1}
# (\mathbf{y}_1 - \boldsymbol\mu_1),
# \qquad
# \Sigma_{2|1} = \Sigma_{22} - \Sigma_{21}\Sigma_{11}^{-1}\Sigma_{12}$$
#
# **That is the whole of GP regression.** A Gaussian process is a distribution over
# *functions*, specified by a mean function $m(x)$ and a covariance function $k(x,x')$;
# conditioning it on observations gives the posterior above. The usual kernel is the
# squared-exponential (RBF):
#
# $$k(x, x') = \sigma^2 \exp\left(-\frac{|x-x'|^2}{2\ell^2}\right)$$
#
# ### The correspondence
#
# $$\gamma(h) = \sigma^2 - C(h)$$
#
# so the Gaussian variogram with sill $s$ and range $a$ is the RBF kernel with variance $s$
# and length scale $\ell = a/\sqrt{2}$. §8 checks it numerically.
#
# | | kriging | Gaussian process |
# |---|---|---|
# | Field | geostatistics | machine learning |
# | Spatial structure via | **variogram** $\gamma(h)$ | **kernel** $k(x,x')$ |
# | Parameters chosen by | fitting $\gamma$ to the data | maximising the marginal likelihood |
# | Mean | estimated (ordinary) or known (simple) | a mean function, often zero |
# | Typical use | 2D/3D spatial fields | any dimension, any input |

# %% [markdown]
# ## 3. The core algorithm
#
# ```python
# A = np.ones((n + 1, n + 1))                  # ordinary kriging
# A[:n, :n] = gamma(pairwise_distances(xk, xk))
# np.fill_diagonal(A[:n, :n], 0.0)
# A[n, n] = 0.0
#
# B = np.ones((n + 1, n_query))
# B[:n] = gamma(pairwise_distances(xk, xq))
#
# sol = np.linalg.solve(A, B)
# w, mu = sol[:n], sol[n]
# prediction = w.T @ yk
# variance   = np.sum(w * B[:n], axis=0) + mu
# ```
#
# ```python
# K = k(Xt, Xt) + noise * np.eye(n)            # Gaussian process
# L = np.linalg.cholesky(K)
# alpha = cho_solve(L, y)
# mean = k(Xt, Xq).T @ alpha
# var  = diag(k(Xq, Xq)) - sum(solve(L, k(Xt, Xq))**2, axis=0)
# ```
#
# ## 4. From data to a fitted variogram

# %%
rng = np.random.default_rng(4)
x_samp = np.linspace(0.0, 10.0, 21)
field_smooth = gp_prior_samples(x_samp, 1, length_scale=4.0, seed=4)[0]

lags, gamma_exp, counts = experimental_variogram(x_samp, field_smooth, n_bins=10)
print(f"{len(x_samp)} samples -> {len(x_samp) * (len(x_samp) - 1) // 2} pairs "
      f"-> {len(lags)} lag bins")
print(f"{'lag':>8s} {'gamma':>9s} {'pairs':>7s}")
for h, g, c in zip(lags, gamma_exp, counts):
    print(f"{h:8.3f} {g:9.4f} {c:7d}")

print(f"\n{'model':14s} {'nugget':>9s} {'sill':>9s} {'range':>9s} {'rms residual':>14s}")
fits = {}
for model in ("spherical", "exponential", "gaussian"):
    p = fit_variogram(lags, gamma_exp, model, counts)
    fits[model] = p
    resid = np.sqrt(np.mean((VARIOGRAMS[model](lags, p["nugget"], p["sill"],
                                               p["range"]) - gamma_exp) ** 2))
    print(f"{model:14s} {p['nugget']:9.4f} {p['sill']:9.4f} {p['range']:9.4f} {resid:14.4e}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
axes[0].plot(x_samp, field_smooth, "ko-", ms=4, lw=1)
axes[0].set(xlabel="x", ylabel="Z(x)", title="the data (a GP sample, $\\ell$ = 4)")
h_fine = np.linspace(0, lags.max() * 1.1, 300)
axes[1].plot(lags, gamma_exp, "ko", ms=6, label="experimental")
for model, p in fits.items():
    axes[1].plot(h_fine, VARIOGRAMS[model](h_fine, p["nugget"], p["sill"], p["range"]),
                 lw=1.3, label=f"{model} fit")
axes[1].axhline(fits["gaussian"]["sill"], color="0.6", ls=":", lw=1, label="sill")
axes[1].set(xlabel="lag h", ylabel=r"$\gamma(h)$", title="the variogram, and three models")
axes[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# The experimental variogram rises and flattens, as the regionalised-variable hypothesis
# requires. Note the pair counts: the shortest lag has the most pairs and the longest the
# fewest, which is why the right-hand points are the unreliable ones and why the fit is
# weighted by count.
#
# All three models fit comparably well here, with the Gaussian lowest. That is typical and
# it is a problem: the *fit* does not tell you which model is right, and §7b shows the
# choice matters for the predictions.
#
# ## 5. IDW against kriging: the comparison from the slides
#
# Two datasets with **identical sample positions** and different spatial correlation. Both
# methods are asked for the value at $x = 4.75$, strictly between two samples.

# %%
QUERY = 4.75
d_query = pairwise_distances(np.array([QUERY]), x_samp)
w_idw = (1.0 / d_query ** 2)
w_idw = w_idw / w_idw.sum()
print(f"IDW weights at x = {QUERY}, four largest "
      f"(these do not depend on the data at all):")
print(f"    {np.round(np.sort(w_idw[0])[::-1][:4], 4)}\n")

for label, length_scale in (("smooth: l = 4.0, 8 samples per correlation length", 4.0),
                            ("medium: l = 1.0, 2 samples per correlation length", 1.0)):
    field = gp_prior_samples(x_samp, 1, length_scale=length_scale, seed=4)[0]
    lg, gm, ct = experimental_variogram(x_samp, field, n_bins=10)
    p = fit_variogram(lg, gm, "gaussian", ct)
    _, _, w_k = ordinary_kriging(x_samp, field, np.array([QUERY]), model="gaussian",
                                 nugget=max(p["nugget"], 1e-6 * p["sill"]),
                                 sill=p["sill"], range_=p["range"], return_weights=True)
    print(f"{label}")
    print(f"    fitted range {p['range']:.3f}, sill {p['sill']:.3f}")
    print(f"    kriging weights, four largest: {np.round(np.sort(w_k[:, 0])[::-1][:4], 4)}")
    print(f"    samples contributing more than 1%: {int((w_k[:, 0] > 0.01).sum())} of "
          f"{len(x_samp)}")

# %% [markdown]
# The IDW row is **the same for both datasets** — it must be, since the positions are the
# same. Kriging gives genuinely different answers:
#
# - On the **smooth** field (range 3.53) it spreads the weight over nine samples:
#   $0.367, 0.364, 0.206, 0.201, \ldots$ — distant points still carry information, because
#   the field is correlated over a long distance.
# - On the **medium** field (range 1.08) it concentrates on the two nearest:
#   $0.636, 0.633$, with the next pair down at $0.119$. Distant points are nearly
#   uncorrelated and so nearly useless.
#
# IDW, meanwhile, puts $0.413$ on each of the two nearest and $0.046$ on the next pair,
# always, because that is what $1/d^2$ says. It is a geometric rule pretending to be a
# statistical one.
#
# ## 6. Accuracy, and the uncertainty estimate

# %%
rng = np.random.default_rng(0)
x_known = np.sort(rng.uniform(0.0, 10.0, 12))
y_known = np.sin(x_known)
x_query = np.linspace(0.0, 10.0, 201)
truth = np.sin(x_query)

pred_k, var_k = ordinary_kriging(x_known, y_known, x_query, model="gaussian",
                                 sill=1.0, range_=1.5, nugget=1e-6)
pred_idw = idw(x_known, y_known, x_query)
sd_k = np.sqrt(var_k)

print(f"kriging rms error  {np.sqrt(np.mean((pred_k - truth) ** 2)):.4f}")
print(f"IDW     rms error  {np.sqrt(np.mean((pred_idw - truth) ** 2)):.4f}   "
      f"({np.sqrt(np.mean((pred_idw - truth) ** 2)) / np.sqrt(np.mean((pred_k - truth) ** 2)):.1f}x worse)")
print(f"\npredicted sd: {sd_k.min():.5f} at a sample, {sd_k.max():.4f} in the largest gap")
print(f"truth inside the 2-sigma band at {np.mean(np.abs(pred_k - truth) < 2 * sd_k) * 100:.0f}%"
      f" of query points")
print(f"correlation between |error| and the predicted sd: "
      f"{np.corrcoef(np.abs(pred_k - truth), sd_k)[0, 1]:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
axes[0].plot(x_query, truth, "k-", lw=2.5, alpha=0.3, label=r"truth $\sin x$")
axes[0].fill_between(x_query, pred_k - 2 * sd_k, pred_k + 2 * sd_k, alpha=0.2,
                     color="C0", label=r"kriging $\pm 2\sigma$")
axes[0].plot(x_query, pred_k, "C0-", lw=1.3, label="kriging")
axes[0].plot(x_query, pred_idw, "C3--", lw=1.3, label="IDW")
axes[0].plot(x_known, y_known, "ko", ms=6, label="samples")
axes[0].set(xlabel="x", ylabel="Z", title="12 samples, two interpolations, one error bar")
axes[0].legend(fontsize=8)
axes[1].plot(sd_k, np.abs(pred_k - truth), "o", ms=3, alpha=0.6)
lim = max(sd_k.max(), np.abs(pred_k - truth).max())
axes[1].plot([0, lim], [0, lim], "k--", lw=1, label="|error| = sd")
axes[1].plot([0, lim], [0, 2 * lim], "k:", lw=1, label=r"|error| = 2 sd")
axes[1].set(xlabel="predicted standard deviation", ylabel="actual |error|",
            title="is the uncertainty honest?")
axes[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# Kriging's rms error is **3.3 times smaller** than IDW's, which is the lesser of the two
# results here.
#
# The important one is the right-hand panel. The predicted standard deviation and the actual
# error are correlated at **0.993**, and the truth lies inside the $\pm2\sigma$ band at
# **100%** of query points. The uncertainty is not decoration: it genuinely knows where the
# answer is unreliable. It is $1.2\times10^{-3}$ at a sample — kriging is an exact
# interpolator, so the error there is zero — and 0.591 in the largest gap.
#
# That the coverage is 100% rather than ~95% means the band is slightly **conservative** on
# this problem, which is the safe direction and is partly because the true function is
# smoother than the fitted variogram assumes.
#
# **This is the capability nothing else in the collection has.** A finite element solution
# does not tell you where it is wrong. Notebook `26` is entirely built on the fact that
# this one does.
#
# ## 7. Failure modes
#
# ### 7a. The kriging matrix is ill-conditioned, and the nugget is the cure
#
# The Gaussian variogram and the RBF kernel are smooth at the origin, which makes their
# Gram matrices nearly singular as soon as the correlation length is comparable to the
# sample spacing.

# %%
print(f"condition number of the covariance matrix, 12 samples on [0, 10]")
print(f"{'range':>8s} {'cond(C)':>12s} {'numerical rank':>16s}")
for a in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
    C = 1.0 - VARIOGRAMS["gaussian"](pairwise_distances(x_known, x_known), 0.0, 1.0, a)
    print(f"{a:8.2f} {np.linalg.cond(C):12.3e} {np.linalg.matrix_rank(C, tol=1e-12):16d}")

y_noisy = np.sin(x_known) + 0.1 * np.random.default_rng(7).normal(size=len(x_known))
print(f"\nat range = 4.0 (cond ~ 3e13), the same solve with and without data noise")
print(f"{'nugget':>9s} {'cond(C)':>12s} {'clean: u(10)':>14s} {'rms':>9s} "
      f"{'+10% noise: u(10)':>19s} {'rms':>10s}")
for nugget in (0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
    C = 1.0 - VARIOGRAMS["gaussian"](pairwise_distances(x_known, x_known), nugget, 1.0, 4.0)
    p_clean, _ = simple_kriging(x_known, y_known, x_query, model="gaussian", sill=1.0,
                                range_=4.0, nugget=nugget, mean=0.0)
    p_noisy, _ = simple_kriging(x_known, y_noisy, x_query, model="gaussian", sill=1.0,
                                range_=4.0, nugget=nugget, mean=0.0)
    print(f"{nugget:9.0e} {np.linalg.cond(C):12.3e} {p_clean[-1]:+14.4f} "
          f"{np.sqrt(np.mean((p_clean - truth) ** 2)):9.4f} {p_noisy[-1]:+19.4f} "
          f"{np.sqrt(np.mean((p_noisy - truth) ** 2)):10.4f}")
print(f"{'truth':>9s} {'':>12s} {np.sin(10.0):+14.4f}")

# %% [markdown]
# The condition number runs from $1.9\times10^{2}$ at range 0.25 to $1.0\times10^{17}$ at
# range 8 — **numerically singular**, with the rank dropping from 12 to 10. The reason is
# structural: a smooth kernel's eigenvalues decay faster than exponentially, so a
# long-correlation Gram matrix is effectively low rank however many samples you have.
#
# The second half of the table is the part that matters, and it is not what a condition
# number alone would suggest.
#
# With **clean data** the ill-conditioned solve is fine: no nugget at all gives
# $u(10) = -0.5440$ against the exact $-0.5440$, rms $10^{-4}$. A huge condition number is a
# statement about *amplification*, and with nothing to amplify there is no error. Adding a
# nugget here only makes things worse, monotonically, by over-smoothing.
#
# Add **10% noise** to the same twelve samples and the same solve returns $u(10) = -9.47$
# with rms **3.20** — the noise has excited the near-null space of the matrix and come back
# amplified. Here the nugget is essential: $10^{-4}$ brings $u(10)$ to $-0.289$ and the rms
# to 0.0836, a **38-fold** improvement, and there is a clear optimum between $10^{-4}$ and
# $10^{-2}$.
#
# So the practical rule is not "always regularise" but: **the condition number tells you the
# amplification factor, and you have to know your noise level to know whether that matters.**
# Clean synthetic data will hide this failure completely, which is how it reaches production.
#
# Three names for the same quantity, which is worth knowing because the literatures do not
# talk to each other: geostatistics calls it the **nugget**, GP regression calls it
# **observation noise**, and numerical linear algebra calls it **Tikhonov regularisation**
# or **jitter**. It is the same number doing the same job, and the geostatistical name is the
# most honest about *why* you set it: it is the variance you do not believe you can resolve.
#
# ### 7b. Fitting a variogram is noisy, and the model choice is not determined
#
# Twenty independent realisations of a field with a known correlation length, fitted
# independently.

# %%
print(f"{'true l':>7s} {'true range':>11s} {'fitted range':>14s} {'sd':>8s} "
      f"{'fitted sill':>12s} {'sd':>8s}")
for length_scale in (0.5, 1.0, 2.0):
    ranges, sills = [], []
    for seed in range(20):
        X = np.sort(np.random.default_rng(100 + seed).uniform(0.0, 100.0, 500))
        Y = gp_prior_samples(X, 1, length_scale=length_scale, variance=1.0,
                             seed=200 + seed)[0]
        lg, gm, ct = experimental_variogram(X, Y, n_bins=25, max_lag=8 * length_scale)
        p = fit_variogram(lg, gm, "gaussian", ct)
        ranges.append(p["range"])
        sills.append(p["sill"])
    ranges, sills = np.array(ranges), np.array(sills)
    print(f"{length_scale:7.1f} {length_scale * np.sqrt(2):11.3f} {ranges.mean():14.3f} "
          f"{ranges.std():8.3f} {sills.mean():12.3f} {sills.std():8.3f}")
print("    (the true sill is 1.0 by construction)")

# %% [markdown]
# The fits are **biased high by about 10%** and **very noisy**: the range's standard
# deviation is 20–30% of its value, and the sill's is 20–36%. Every mean is within one
# standard deviation of the truth, so nothing is broken — but a single fitted variogram, from
# 500 samples, is only good to a few tens of percent.
#
# This is why Matheron's successors insisted that variogram modelling is a judgement step
# rather than a regression, and why practitioners inspect the fit by eye. Automating it
# without looking is how kriging quietly goes wrong.
#
# ### 7c. Ordinary and simple kriging disagree where it matters
#
# They coincide near the data and diverge in extrapolation, where the question "what is the
# mean?" is the only thing left to answer.

# %%
x_ext = np.linspace(0.0, 16.0, 161)       # samples only reach x = 9.35
print(f"samples span [{x_known.min():.2f}, {x_known.max():.2f}], data mean "
      f"{y_known.mean():+.4f}")
p_ok, _ = ordinary_kriging(x_known, y_known, x_ext, model="gaussian", sill=1.0,
                           range_=1.5, nugget=1e-6)
p_sk0, _ = simple_kriging(x_known, y_known, x_ext, model="gaussian", sill=1.0,
                          range_=1.5, nugget=1e-6, mean=0.0)
p_skm, _ = simple_kriging(x_known, y_known, x_ext, model="gaussian", sill=1.0,
                          range_=1.5, nugget=1e-6, mean=float(y_known.mean()))
print(f"{'x':>6s} {'ordinary':>11s} {'simple(0)':>11s} {'simple(mean)':>14s} {'truth':>9s}")
for xv in (8.0, 10.0, 12.0, 16.0):
    i = int(np.argmin(np.abs(x_ext - xv)))
    print(f"{xv:6.1f} {p_ok[i]:+11.4f} {p_sk0[i]:+11.4f} {p_skm[i]:+14.4f} "
          f"{np.sin(xv):+9.4f}")

# %% [markdown]
# Inside the data ($x = 8$) all three agree. Outside it they revert to different things:
# simple kriging with mean 0 decays to 0, simple kriging with the data mean decays to
# $+0.273$, and ordinary kriging decays to its own estimate of the mean ($+0.018$). By $x = 16$ none of
# them resembles $\sin(16) = -0.288$, and none of them claims to — the variance has grown to
# the sill.
#
# **Kriging does not extrapolate.** It reverts to the mean, with the full prior variance.
# That is the correct behaviour for an interpolator with a stationarity assumption, and it is
# a trap if you expected a trend to continue.
#
# ## 8. Kriging and Gaussian processes are the same algorithm
#
# The slides assert it; here it is checked. Gaussian variogram with sill $s$ and range $a$,
# against the RBF kernel with variance $s$ and $\ell = a/\sqrt{2}$.

# %%
print(f"{'range a':>8s} {'sill s':>8s} {'l = a/sqrt2':>12s} {'max |mean diff|':>17s} "
      f"{'max |var diff|':>16s}")
for a, s_ill in ((0.5, 1.0), (1.0, 2.5), (2.0, 1.0), (4.0, 0.7)):
    p_sk, v_sk = simple_kriging(x_known, y_known, x_query, model="gaussian", sill=s_ill,
                                range_=a, nugget=1e-8 * s_ill, mean=0.0)
    p_gp, v_gp = gp_posterior(x_known, y_known, x_query, kernel="rbf",
                              length_scale=a / np.sqrt(2), variance=s_ill,
                              noise=1e-8 * s_ill)
    print(f"{a:8.1f} {s_ill:8.1f} {a / np.sqrt(2):12.4f} "
          f"{np.max(np.abs(p_sk - p_gp)):17.3e} {np.max(np.abs(v_sk - v_gp)):16.3e}")

# %% [markdown]
# Agreement from $4\times10^{-14}$ to $4\times10^{-7}$ in the mean, and to the size of the
# nugget in the variance. They are the same computation. The remaining difference is
# round-off from the differently conditioned matrices (§7a) and the nugget's own contribution
# to the variance.
#
# **Both the prior and the posterior are distributions over functions.** That is the GP
# framing, and seeing it is worth more than the formula.

# %%
x_dense = np.linspace(-3.0, 3.0, 201)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, length_scale in zip(axes[:2], (1.0, 0.3)):
    for sample in gp_prior_samples(x_dense, 5, length_scale=length_scale, seed=1):
        ax.plot(x_dense, sample, lw=1.1)
    ax.fill_between(x_dense, -2, 2, color="0.85", zorder=-1)
    ax.set(xlabel="x", ylim=(-3, 3),
           title=rf"prior samples, $\ell$ = {length_scale}")
x_obs = np.array([-2.0, -0.5, 0.3, 1.8])
y_obs = np.sin(2.0 * x_obs)
m_post, v_post = gp_posterior(x_obs, y_obs, x_dense, length_scale=0.6, variance=1.0,
                              noise=1e-8)
sd_post = np.sqrt(v_post)
axes[2].fill_between(x_dense, m_post - 2 * sd_post, m_post + 2 * sd_post, alpha=0.25,
                     color="C0")
for sample in gp_prior_samples(x_dense, 3, length_scale=0.6, seed=7):
    pass
axes[2].plot(x_dense, m_post, "C0-", lw=1.6, label="posterior mean")
axes[2].plot(x_obs, y_obs, "ko", ms=7, label="4 observations")
axes[2].set(xlabel="x", ylim=(-3, 3), title=r"posterior, $\ell$ = 0.6")
axes[2].legend(fontsize=8)
fig.suptitle("A Gaussian process is a distribution over functions; data narrows it")
fig.tight_layout()
plt.show()

# %% [markdown]
# The length scale controls how wiggly the prior functions are; conditioning on four points
# pins the posterior down near them and lets it open back up to the prior width in between
# and outside. The shaded band at $x = 3$ is the prior's $\pm2\sigma$ again — no data, no
# information.
#
# ### Choosing the hyperparameters without a validation set
#
# A GP can pick its own length scale by maximising the **log marginal likelihood**, which
# has the fit-versus-complexity trade-off built in — a short length scale fits anything and
# is penalised by the determinant term.

# %%
print(f"{'length scale':>13s} {'log marginal likelihood':>25s}")
scales = np.array([0.1, 0.2, 0.4, 0.6, 1.0, 1.5, 2.5, 5.0])
lmls = [log_marginal_likelihood(x_known, y_known, length_scale=ls, variance=1.0,
                                noise=1e-6) for ls in scales]
for ls, lml in zip(scales, lmls):
    marker = "  <- maximum" if lml == max(lmls) else ""
    print(f"{ls:13.2f} {lml:25.3f}{marker}")
best = scales[int(np.argmax(lmls))]
p_best, v_best = gp_posterior(x_known, y_known, x_query, length_scale=best, variance=1.0,
                              noise=1e-6)
print(f"\nrms error at the selected l = {best}: "
      f"{np.sqrt(np.mean((p_best - truth) ** 2)):.4f}")
for ls in (0.2, 5.0):
    p_o, _ = gp_posterior(x_known, y_known, x_query, length_scale=ls, variance=1.0,
                          noise=1e-6)
    print(f"rms error at l = {ls:<4} (not selected):      "
          f"{np.sqrt(np.mean((p_o - truth) ** 2)):.4f}")

# %% [markdown]
# The marginal likelihood peaks at $\ell = 2.5$, and that choice gives rms **0.0029** —
# against 0.0544 at $\ell = 5$ and 0.5535 at $\ell = 0.2$. It picked the best of the eight,
# using **no held-out data at all**. Compare notebook `22` §7c, where the weight decay had to
# be chosen by validation because a network has no equivalent quantity.
#
# One caveat that connects to §7a: at $\ell = 5$ the log marginal likelihood collapses to
# $-1.4\times10^{4}$. That is not a real preference — it is the log-determinant of a
# numerically singular Gram matrix. The likelihood is only trustworthy where the matrix
# is.
#
# ### Cost
#
# | | kriging / GP | IDW | a neural network (`22`) |
# |---|---|---|---|
# | Setup | $\mathcal{O}(n^3)$ factorise | none | training |
# | Per query | $\mathcal{O}(n)$ mean, $\mathcal{O}(n^2)$ variance | $\mathcal{O}(n)$ | $\mathcal{O}(\text{params})$ |
# | Memory | $\mathcal{O}(n^2)$ | $\mathcal{O}(n)$ | $\mathcal{O}(\text{params})$ |
# | Exact at the samples | **yes** (zero nugget) | yes | no |
# | Gives an uncertainty | **yes** | no | no |
# | Hyperparameters chosen by | **marginal likelihood** | nothing to choose | validation |
# | Practical limit | $n \sim 10^4$ | $n$ huge | $n$ huge |
#
# The $\mathcal{O}(n^3)$ factorisation and $\mathcal{O}(n^2)$ memory are the binding
# constraint, and they are why exact GPs stop around $10^4$ points — hence the literature on
# sparse and inducing-point approximations. For the application in notebook `26` that limit
# is irrelevant: the whole point there is that you can only afford a few dozen evaluations.

# %% [markdown]
# ## 9. Exercises
#
# 1. Extend §5 to 2D with an **anisotropic** field — correlation length 4 in $x$ and 0.5 in
#    $y$. Both IDW and isotropic kriging will get it wrong. Implement a geometric anisotropy
#    correction (rescale the coordinates before computing distances) and measure the
#    improvement.
# 2. §7b found variogram fitting biased high by ~10%. Compare it against maximising the log
#    marginal likelihood of §8 on the same 20 realisations. Which estimator of the range is
#    less biased, and which has lower variance?
# 3. Kriging is exact at the samples with a zero nugget, which §7a showed is numerically
#    dangerous. Implement the standard compromise — a small nugget plus the *noise-free*
#    prediction formula — and check whether you can keep both exactness and a condition
#    number below $10^{8}$.
# 4. Use kriging as a **surrogate** for something expensive from earlier in the collection:
#    sample the Sod-problem $L_1$ error from notebook `16` over the two-dimensional space
#    (Courant number, cell count), fit a GP to 15 runs, and predict the error elsewhere. How
#    close does it get, and where is its uncertainty largest?
#
# ## 10. References
#
# - Klimo, *Počítačová fyzika 1*, lecture 11 (`refs/2025/lekce11.pptx`) — kriging history,
#   the variogram, the IDW comparison, the ordinary kriging system, and the Gaussian process
#   material this notebook follows.
# - Krige, *A statistical approach to some basic mine valuation problems on the Witwatersrand*,
#   J. Chem. Metall. Min. Soc. South Africa 52 (1951) 119.
# - Matheron, *Principles of geostatistics*, Economic Geology 58 (1963) 1246 — regionalised
#   variables, the variogram, and the name "kriging".
# - Cressie, *Statistics for Spatial Data*, revised ed., Wiley 1993 — the standard reference
#   for §2 and §7.
# - Rasmussen, Williams, *Gaussian Processes for Machine Learning*, MIT Press 2006 — the GP
#   side of §2 and §8, including the marginal likelihood. Freely available.
# - Shepard, *A two-dimensional interpolation function for irregularly-spaced data*, ACM
#   National Conference 1968 — inverse distance weighting.
# - Van Wynsberghe, *Kriging the French temperatures*,
#   https://github.com/cvanwynsberghe/tds-kriging — the worked example the slides link to.
# - Implementation: `shared/cfphys/ml/kriging.py`.
