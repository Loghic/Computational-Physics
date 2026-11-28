# %% [markdown]
# # 23 — Physics-informed neural networks, and learning the equation itself
#
# **What this is for.** Notebook `22` fitted a network to data. This one puts the *governing
# equation* into the loss function, so the network is trained to satisfy a PDE rather than to
# match samples.
#
# The appeal is obvious: no mesh, no stencil, no linear system, no CFL condition. Write the
# residual, sample some points, minimise. The same four lines handle 1D and 3D, regular and
# irregular domains, linear and nonlinear operators.
#
# The measurements in §6 and §7 say something less comfortable, and it is the honest state of
# the field: **for a forward problem that a classical method can solve, the classical method
# wins by three orders of magnitude in cost.** Finite elements reach $6.8\times10^{-7}$ on
# the test problem in 2.9 milliseconds; the PINN reaches $7.4\times10^{-7}$ in 4.2 seconds.
# Where PINNs genuinely win is §7a — recovering an unknown *coefficient* from eight scattered
# noisy measurements, which is a one-line change here and a research project for a
# finite element code.
#
# §8 covers a different idea from the same lecture: **SINDy**, which does not approximate the
# solution at all. It recovers the governing equation, as a readable formula, from a measured
# trajectory.
#
# **Read before:** `22_neural_networks` (what a network is, what gradient descent does, and
# §6 there — the representability/findability gap recurs here), `14_fem` (the comparison
# target, and §7 there for the boundary-layer problem of §7c), `05_chaos_nonlinear` §4 (the
# Lorenz system that §8 recovers).
# **Next:** `24_genetic_expert`.
#
# **Requires torch**, which is the optional extra: `uv sync --extra ml`.

# %%
import time

import numpy as np
import matplotlib.pyplot as plt
import torch

from cfphys.chaos import integrate_rk4, lorenz_rhs
from cfphys.ml import (finite_difference_derivative, format_equations, polynomial_library,
                       sparsity, stlsq)
from cfphys.ml.pinn import (PINN, collocation, derivatives, grad, hard_bc, l2_error,
                            train_pinn)
from cfphys.pde import l2_error as fem_l2_error, solve_poisson_fem
from cfphys.util import use_style

use_style()
PI = np.pi
print(f"torch {torch.__version__}, default dtype {torch.get_default_dtype()}")

# %% [markdown]
# ## 2. Theory
#
# ### The idea
#
# Represent the solution of a PDE by a network, $u(x) \approx u_\theta(x)$, and define the
# loss directly from the equation. For $\mathcal{N}[u] = f$ on $\Omega$ with
# $\mathcal{B}[u] = g$ on $\partial\Omega$:
#
# $$L(\theta) = \underbrace{\frac{w_r}{N_r}\sum_{i}
# \left|\mathcal{N}[u_\theta](x_i) - f(x_i)\right|^2}_{\text{PDE residual}}
# + \underbrace{\frac{w_b}{N_b}\sum_{j}
# \left|\mathcal{B}[u_\theta](x_j) - g(x_j)\right|^2}_{\text{boundary}}
# + \underbrace{\frac{w_d}{N_d}\sum_{k}
# \left|u_\theta(x_k) - u_k^{\text{obs}}\right|^2}_{\text{data, if any}}$$
#
# The $x_i$ are **collocation points**. They are not a mesh: there is no connectivity, no
# ordering, no spacing requirement. They can be random.
#
# ### Why this needs automatic differentiation
#
# The residual contains derivatives of $u_\theta$ with respect to $x$ — the network's
# *input*. Notebook `22`'s hand-written backward pass computes $\partial L/\partial \theta$,
# derivatives with respect to parameters, and cannot produce these. A general autodiff
# engine can, and can do it repeatedly:
#
# ```python
# u   = net(x)
# u_x = torch.autograd.grad(u,   x, torch.ones_like(u),   create_graph=True)[0]
# u_xx= torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
# ```
#
# `create_graph=True` is the whole trick: it keeps the derivative itself differentiable, so
# `u_xx` can appear in a loss that is then differentiated with respect to $\theta$. The
# derivatives are **exact** — no truncation error, no $h$ to choose. That is a genuine
# advantage over finite differences and it is often oversold, because truncation error was
# rarely the limiting factor.
#
# ### Hard versus soft boundary conditions
#
# The boundary term above is a *penalty*: the conditions hold approximately, to whatever
# accuracy the optimiser reaches, and their importance relative to the PDE is set by $w_b$ —
# which nothing determines. The alternative is to build them in:
#
# $$u_\theta(x) = \underbrace{\ell(x)}_{\text{satisfies the BCs}}
# + \underbrace{(x-a)(b-x)}_{\text{vanishes on }\partial\Omega} N_\theta(x)$$
#
# Now *every* network satisfies $u(a) = u_a$ and $u(b) = u_b$ exactly, the boundary term
# disappears, and so does its weight. §7b measures what that is worth: a factor of 660 in
# accuracy across plausible values of $w_b$.
#
# ### Why Adam then L-BFGS
#
# Adam finds the right basin cheaply but converges slowly once there. L-BFGS builds a
# curvature estimate and finishes the job, and on a smooth residual it is the difference
# between $10^{-5}$ and $10^{-7}$. Every PINN result below uses Adam followed by L-BFGS,
# which is the standard recipe from Raissi's original paper.
#
# ### What the loss does *not* tell you
#
# A small residual at the collocation points does not bound the error between them. There is
# no equivalent of the finite element error estimate, no Lax equivalence theorem, no
# convergence order. In practice you discover the error by having an exact solution — which
# is why §4 uses one.

# %% [markdown]
# ## 3. The core algorithm
#
# ```python
# def residual(net, x):
#     u, u_x, u_xx = derivatives(net, x, order=2)
#     return -u_xx - f(x)                       # the PDE, written literally
#
# for step in range(n_steps):
#     opt.zero_grad()
#     x = x_colloc.clone().requires_grad_(True)
#     loss = (residual(net, x) ** 2).mean() + w_bc * bc_loss(net)
#     loss.backward()
#     opt.step()
# ```
#
# That is the entire method. The line `return -u_xx - f(x)` is the discretisation — except
# that nothing is discretised.
#
# ## 4. Minimal example: the Poisson problem of notebook `14`
#
# $-u'' = \pi^2\sin(\pi x)$ on $[0,1]$ with $u(0) = u(1) = 0$, exact solution
# $u = \sin(\pi x)$. The same problem notebook `12` solved with finite differences and `14`
# with finite elements, so the comparison in §6 is like for like.

# %%
exact = lambda x: np.sin(PI * x)
f_torch = lambda x: PI ** 2 * torch.sin(PI * x)
f_numpy = lambda x: PI ** 2 * np.sin(PI * x)


def make_hard_poisson(net):
    """u with the boundary conditions built in, and the matching residual."""
    u = hard_bc(net, 0.0, 1.0, 0.0, 0.0)

    def residual(_, x):
        return -grad(grad(u(x), x), x) - f_torch(x)

    return u, residual


def soft_residual(net, x):
    _, _, u_xx = derivatives(net, x, order=2)
    return -u_xx - f_torch(x)


def soft_bc(net):
    return torch.mean(net(torch.tensor([[0.0], [1.0]])) ** 2)


x_colloc = collocation(0.0, 1.0, 100)
net_warm = PINN((1, 16, 16, 1), seed=0)
_, warm_res = make_hard_poisson(net_warm)
train_pinn(net_warm, warm_res, collocation(0.0, 1.0, 20), steps=50)   # warm up torch

print(f"{'boundary conditions':22s} {'optimiser':24s} {'rel L2':>11s} {'PDE loss':>11s} "
      f"{'BC loss':>11s}")
results = {}
for bc_kind in ("soft", "hard"):
    for label, steps, lbfgs in (("Adam 5,000", 5000, 0), ("Adam 5,000 + L-BFGS 500", 5000, 500)):
        net = PINN((1, 32, 32, 1), seed=0)
        if bc_kind == "hard":
            u_fn, res = make_hard_poisson(net)
            hist = train_pinn(net, res, x_colloc, steps=steps, lr=1e-3, lbfgs_steps=lbfgs)
        else:
            u_fn, res = (lambda x: net(x)), soft_residual
            hist = train_pinn(net, res, x_colloc, bc_fn=soft_bc, steps=steps, lr=1e-3,
                              lbfgs_steps=lbfgs)
        err = l2_error(u_fn, exact, 0.0, 1.0)
        results[(bc_kind, lbfgs)] = (u_fn, err)
        print(f"{bc_kind:22s} {label:24s} {err:11.3e} {hist['pde'][-1]:11.2e} "
              f"{hist['bc'][-1]:11.2e}")

xs_plot = np.linspace(0, 1, 400)
xt_plot = torch.tensor(xs_plot.reshape(-1, 1))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
axes[0].plot(xs_plot, exact(xs_plot), "k-", lw=3, alpha=0.3, label=r"exact $\sin(\pi x)$")
with torch.no_grad():
    axes[0].plot(xs_plot, results[("hard", 500)][0](xt_plot).numpy(), "C0--", lw=1.4,
                 label="PINN, hard BC")
axes[0].plot(x_colloc.numpy(), np.zeros(len(x_colloc)), "r|", ms=8,
             label="collocation points")
axes[0].set(xlabel="x", ylabel="u", title="the solution, and the points it was trained on")
axes[0].legend(fontsize=8)
for (bc_kind, lbfgs), (u_fn, _) in results.items():
    with torch.no_grad():
        err = np.abs(u_fn(xt_plot).numpy().ravel() - exact(xs_plot))
    axes[1].semilogy(xs_plot, np.maximum(err, 1e-16), lw=1.1,
                     label=f"{bc_kind} BC, {'+L-BFGS' if lbfgs else 'Adam only'}")
axes[1].set(xlabel="x", ylabel="|error|", title="L-BFGS buys two orders of magnitude")
axes[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# L-BFGS after Adam improves the error from $3\times10^{-5}$ to $7\times10^{-7}$ — a factor
# of 40 — for a 10% increase in iterations. That is not a tuning detail; it is why the
# standard recipe has two stages.
#
# Note the collocation points in the left panel. There are 100 of them, they carry no
# connectivity, and the network is evaluated nowhere near them when the error is measured.
# Nothing guarantees the behaviour in between; §6 checks it.
#
# ## 5. Behaviour: how many collocation points are needed?

# %%
print(f"{'collocation points':>19s} {'rel L2':>12s}")
for n_colloc in (5, 10, 20, 50, 100, 200, 400):
    net = PINN((1, 32, 32, 1), seed=0)
    u_fn, res = make_hard_poisson(net)
    train_pinn(net, res, collocation(0.0, 1.0, n_colloc), steps=3000, lr=1e-3,
               lbfgs_steps=400)
    print(f"{n_colloc:19d} {l2_error(u_fn, exact, 0.0, 1.0):12.4e}")

# %% [markdown]
# The error falls from 5 to 20 points and then **stops**, flat at around
# $6\times10^{-7}$ from 20 points to 400. Twenty collocation points is enough to pin down
# $\sin(\pi x)$; beyond that the limit is the optimiser, not the sampling.
#
# This is notebook `22` §6 again in a different guise. There the extra capacity was wasted;
# here the extra data is. In both cases the plateau is an **optimisation floor**, and the
# diagnostic is the same: if adding resolution does not help, the bottleneck is not
# resolution.
#
# It also means a PINN has no convergence order in the sense `12`–`21` used the term. There
# is no $h$ to refine. You cannot buy accuracy by sampling more, only by optimising better.
#
# ## 6. Cost: the comparison that matters
#
# The same problem, the same error measure — relative $L_2$ over the whole domain,
# integrated, not sampled at nodes.
#
# (A caution on the comparison: 1D linear finite elements are *nodally exact* for this
# operator, so measuring the FEM error only at its nodes gives $10^{-14}$ and means nothing.
# Both methods below are scored by the same domain integral.)

# %%
norm_l2 = np.sqrt(0.5)              # ||sin(pi x)||_2 on [0,1]
print(f"{'method':32s} {'dof':>6s} {'rel L2':>11s} {'wall time':>12s}")
for order in (1, 2):
    for n_elem in (4, 8, 16, 32, 64):
        nodes = np.linspace(0.0, 1.0, n_elem + 1)
        solve_poisson_fem(nodes, f_numpy, order=order)        # warm up
        t0 = time.perf_counter()
        dof_x, u_fem = solve_poisson_fem(nodes, f_numpy, order=order)
        dt = time.perf_counter() - t0
        err = fem_l2_error(dof_x, u_fem, exact, order=order) / norm_l2
        print(f"{f'FEM order {order}, {n_elem} elements':32s} {len(dof_x):6d} {err:11.3e} "
              f"{dt * 1e3:9.2f} ms")
for sizes, steps, lbfgs in (((1, 16, 16, 1), 2000, 200), ((1, 32, 32, 1), 5000, 500)):
    net = PINN(sizes, seed=0)
    u_fn, res = make_hard_poisson(net)
    t0 = time.perf_counter()
    train_pinn(net, res, x_colloc, steps=steps, lr=1e-3, lbfgs_steps=lbfgs)
    dt = time.perf_counter() - t0
    print(f"{f'PINN {sizes[1]}x2, {steps} + {lbfgs} it':32s} {net.n_params:6d} "
          f"{l2_error(u_fn, exact, 0.0, 1.0):11.3e} {dt:9.2f} s ")

# %% [markdown]
# Quadratic finite elements on 64 elements: **$6.8\times10^{-7}$ in 2.9 ms** with 129
# degrees of freedom. The PINN: **$7.4\times10^{-7}$ in 4.2 s** with 1,153 parameters.
#
# Same accuracy. The PINN is about **1,400 times slower** and uses **nine times** as many
# unknowns — and the finite element method comes with a convergence order (the order-1 rows
# show ratios of exactly 4.00, the order-2 rows exactly 8.0, matching notebook `14`), an
# error estimate, and a direct solve instead of an iteration that may not converge.
#
# This is not a criticism of the implementation. It is the structural situation: a classical
# method exploits the locality of the operator to get a sparse linear system, and a PINN
# throws that away in exchange for generality. **If a classical method applies, use it.**
#
# So why does anyone use PINNs? §7a.
#
# ## 7. Where PINNs win, and where they fail
#
# ### 7a. The inverse problem — this is the real argument
#
# Now suppose the diffusivity $\kappa$ in $-\kappa u'' = f$ is **unknown**, and all you have
# is eight noisy measurements of $u$ at scattered points. Recover $\kappa$.
#
# For a finite element code this is an outer optimisation loop around a solver, with
# adjoints or finite differences for the sensitivity. For a PINN it is one extra line:
# add $\kappa$ to the list of parameters the optimiser is already updating.

# %%
KAPPA_TRUE = 0.5
u_true = lambda x: np.sin(PI * x) / KAPPA_TRUE

print(f"true kappa = {KAPPA_TRUE}, so u = {1 / KAPPA_TRUE:.0f} sin(pi x)")
print(f"{'data points':>12s} {'noise':>8s} {'recovered kappa':>17s} {'error':>8s} "
      f"{'u rel L2':>11s}")
for n_data, noise in ((8, 0.0), (8, 0.01), (8, 0.05), (20, 0.05), (8, 0.20)):
    rng = np.random.default_rng(3)
    x_data = np.sort(rng.uniform(0.05, 0.95, n_data))
    u_data = u_true(x_data) * (1.0 + noise * rng.normal(size=n_data)) if noise \
        else u_true(x_data)
    xd = torch.tensor(x_data.reshape(-1, 1))
    ud = torch.tensor(u_data.reshape(-1, 1))

    net = PINN((1, 32, 32, 1), seed=1)
    log_kappa = torch.tensor([0.0], requires_grad=True)     # learn log kappa: stays positive
    u_fn = hard_bc(net, 0.0, 1.0, 0.0, 0.0)

    def residual(_, x):
        return -torch.exp(log_kappa) * grad(grad(u_fn(x), x), x) - f_torch(x)

    train_pinn(net, residual, x_colloc, data_fn=lambda _: torch.mean((u_fn(xd) - ud) ** 2),
               steps=8000, lr=2e-3, w_data=10.0, lbfgs_steps=500,
               extra_params=[log_kappa])
    kappa = float(torch.exp(log_kappa).detach())
    print(f"{n_data:12d} {noise * 100:7.1f}% {kappa:17.5f} "
          f"{abs(kappa / KAPPA_TRUE - 1) * 100:7.2f}% {l2_error(u_fn, u_true, 0, 1):11.3e}")

# %% [markdown]
# From eight noise-free measurements, $\kappa$ comes back as **0.50000** — exact to five
# digits. More interestingly, the noise does **not** propagate proportionally: 5% noise on
# the data gives a 2.0% error in $\kappa$, and 20% noise gives 8.6%. The PDE residual is
# acting as a regulariser — the solution is not free to chase the noise, because it also has
# to satisfy the equation. Twenty points at 5% noise do better than eight (0.54% against
# 2.0%), as they should.
#
# **This is what PINNs are for.** The mesh-free property is a convenience; the ability to
# treat unknown coefficients, unknown boundary conditions and sparse noisy data as *just
# more terms in the same loss* is a genuine structural advantage, and it is why the method
# is used in practice despite §6.
#
# ### 7b. Soft boundary conditions: a factor of 660 from a parameter nothing determines

# %%
print(f"{'w_bc':>10s} {'rel L2':>11s} {'PDE loss':>11s} {'BC loss':>11s} {'u(0)':>12s}")
for w_bc in (1e-3, 1e-1, 1.0, 1e2, 1e4, 1e6):
    net = PINN((1, 32, 32, 1), seed=0)
    hist = train_pinn(net, soft_residual, x_colloc, bc_fn=soft_bc, steps=4000, lr=1e-3,
                      w_bc=w_bc, lbfgs_steps=400)
    with torch.no_grad():
        u_at_0 = float(net(torch.tensor([[0.0]])))
    print(f"{w_bc:10.0e} {l2_error(lambda x: net(x), exact, 0, 1):11.3e} "
          f"{hist['pde'][-1]:11.2e} {hist['bc'][-1]:11.2e} {u_at_0:+12.3e}")
print(f"{'hard BC':>10s} {results[('hard', 500)][1]:11.3e} "
      f"{'':>11s} {'exactly 0':>11s} {0.0:+12.3e}")

# %% [markdown]
# The accuracy spans $4.9\times10^{-7}$ to $3.3\times10^{-4}$ — a factor of **660** — across
# six plausible values of a weight that no principle fixes. The two ends fail for opposite
# reasons: at $w_b = 10^{-3}$ the boundary condition is simply not enforced ($u(0) =
# -4.6\times10^{-4}$ instead of 0), and at $w_b = 10^{6}$ the PDE residual is four orders of
# magnitude worse because the optimiser is spending its effort on the boundary.
#
# The hard constraint of §2 lands within a factor of 1.5 of the best tuned soft weight, with
# $u(0) = 0$ **exactly**, and no parameter to choose. Whenever the geometry allows it, build
# the boundary conditions in.
#
# This generalises beyond boundaries. Any multi-term loss — PDE plus data plus boundary plus
# initial conditions, each with its own units and magnitude — has the same problem, and it is
# the single most common reason a PINN does not converge.
#
# ### 7c. Sharp layers, which is the same wall notebook `14` hit
#
# $-\nu u'' + u' = 0$ with $u(0) = 0$, $u(1) = 1$: steady advection-diffusion, exact
# solution $u = (1 - e^{x/\nu})/(1 - e^{1/\nu})$, a boundary layer of width $\nu$ at $x = 1$.
# Notebook `14` §7 showed plain Galerkin finite elements oscillating here and SUPG fixing it.

# %%
exact_layer = lambda x, nu: (1.0 - np.exp(x / nu)) / (1.0 - np.exp(1.0 / nu))
print(f"{'nu':>8s} {'Peclet':>8s} {'layer width':>12s} {'PINN rel L2':>13s}")
layer_fits = {}
for nu in (1.0, 0.1, 0.03, 0.01, 0.003):
    net = PINN((1, 32, 32, 1), seed=0)
    u_fn = hard_bc(net, 0.0, 1.0, 0.0, 1.0)

    def residual(_, x, nu=nu):
        u_x = grad(u_fn(x), x)
        return -nu * grad(u_x, x) + u_x

    train_pinn(net, residual, collocation(0.0, 1.0, 200), steps=8000, lr=1e-3,
               lbfgs_steps=600)
    err = l2_error(u_fn, lambda x: exact_layer(x, nu), 0.0, 1.0)
    layer_fits[nu] = u_fn
    print(f"{nu:8.3f} {1.0 / nu:8.1f} {nu:12.3f} {err:13.3e}")

fig, ax = plt.subplots(figsize=(7, 4.3))
for nu, colour in ((0.1, "C0"), (0.01, "C1"), (0.003, "C3")):
    ax.plot(xs_plot, exact_layer(xs_plot, nu), colour + "-", lw=2.5, alpha=0.35)
    with torch.no_grad():
        ax.plot(xs_plot, layer_fits[nu](xt_plot).numpy(), colour + "--", lw=1.4,
                label=rf"$\nu$ = {nu}")
ax.set(xlabel="x", ylabel="u", ylim=(-0.4, 1.4),
       title=r"solid = exact, dashed = PINN. The layer narrows; the PINN stops seeing it")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# The error grows from $9.6\times10^{-7}$ at $\nu = 1$ to **22.9** at $\nu = 0.003$ — a
# relative error of over 2,000%, meaning the answer is not merely inaccurate but has nothing
# to do with the solution. Seven orders of magnitude of degradation over a 333-fold range in
# Péclet number.
#
# The mechanism is instructive. The residual $-\nu u'' + u'$ is minimised almost everywhere
# by the constant-gradient solution, because the layer occupies a fraction $\nu$ of the
# domain and so contributes a fraction $\nu$ of the collocation points. **The loss is an
# average, and an average does not care about a thin region.** The optimiser is behaving
# correctly; the objective is wrong.
#
# A finite element method has the same difficulty at high Péclet — notebook `14` §7 measured
# it oscillating to $-0.70$ — but with two differences: it *fails loudly*, with visible
# oscillations, and there is a known cure (SUPG) with a theory behind it. The PINN fails
# quietly, returning a smooth and entirely wrong function. The PINN remedies —
# residual-based adaptive sampling, domain decomposition, curriculum training on decreasing
# $\nu$ — are active research rather than settled practice.
#
# ### 7d. There is no error estimate
#
# Every error in this notebook was measured against an exact solution. On a problem where
# you have one, you do not need the PINN; on a problem where you do not, you have no way to
# know the error. The residual at the collocation points bounds nothing between them.
#
# This, more than cost, is the reason PINNs have not replaced classical solvers for forward
# problems: a simulation you cannot put an error bar on is hard to use for anything that
# matters.

# %% [markdown]
# ## 8. SINDy: recovering the equation instead of the solution
#
# A different idea from the same lecture, and in some ways the opposite one. A PINN assumes
# you know the equation and want the solution. **SINDy** assumes you have measured a
# trajectory and want the *equation*.
#
# Build a library $\Theta(\mathbf{x})$ of candidate terms — monomials, trigonometric
# functions, whatever is plausible — evaluate each at every sample, and solve
#
# $$\dot{\mathbf{x}} = \Theta(\mathbf{x})\,\Xi$$
#
# for the coefficients. The physical insight that makes this work: **almost every entry of
# $\Xi$ is zero.** Real governing equations have a handful of terms. So solve it with a
# sparsity constraint — here sequentially thresholded least squares — and whatever survives
# is the equation, written out in symbols a person can read.
#
# Test on the Lorenz system of notebook `05`, whose answer we know:
#
# $$\dot x = 10(y - x), \qquad \dot y = 28x - y - xz, \qquad \dot z = -\tfrac{8}{3}z + xy$$

# %%
DT = 0.002
trajectory = integrate_rk4(lorenz_rhs, np.array([-8.0, 8.0, 27.0]), DT, 5000)
print(f"input: a single trajectory, {trajectory.shape[0]} samples over t = {DT * 5000}")
print("        no knowledge of the equations is used, only x(t)\n")


def run_sindy(traj, dt, noise=0.0, threshold=0.2, degree=2, seed=0):
    rng = np.random.default_rng(seed)
    X = traj + noise * np.std(traj, axis=0) * rng.normal(size=traj.shape) if noise \
        else traj.copy()
    dX, interior = finite_difference_derivative(X, dt)
    theta, names = polynomial_library(X[interior], degree=degree)
    return stlsq(theta, dX, threshold=threshold), names


xi, names = run_sindy(trajectory, DT)
print("recovered from clean data:")
for line in format_equations(xi, names, ["dx/dt", "dy/dt", "dz/dt"]):
    print("   ", line)
print(f"\n    {sparsity(xi)} nonzero coefficients out of {xi.size} candidates "
      f"(the true system has 7)")
print(f"    library terms considered: {names}")

# %% [markdown]
# From one trajectory and no physical input, with coefficients $-9.999$, $+9.999$, $+27.992$,
# $-0.998$, $-1.000$, $-2.666$, $+1.000$ against the exact $-10$, $+10$, $+28$, $-1$, $-1$,
# $-2.667$, $+1$. Seven terms out of thirty candidates, and they are the right seven.
#
# This is qualitatively different from everything else in this part of the collection. The
# output is not a fitted function — it is a **formula**, which can be read, checked against
# dimensional analysis, published, and used in a conventional solver.
#
# ### How much noise does it tolerate?

# %%
print(f"{'noise':>8s} {'terms':>7s} {'sigma':>9s} {'rho':>9s} {'beta':>9s} {'xz':>9s} "
      f"{'xy':>9s}")
print(f"{'exact':>8s} {7:7d} {10.0:9.3f} {28.0:9.3f} {-8 / 3:9.3f} {-1.0:9.3f} {1.0:9.3f}")
for noise in (0.0, 0.0001, 0.001, 0.005, 0.01, 0.05):
    xi_n, names_n = run_sindy(trajectory, DT, noise=noise)
    coef = lambda nm, j: float(xi_n[names_n.index(nm), j]) if nm in names_n else 0.0
    print(f"{noise:8.4f} {sparsity(xi_n):7d} {-coef('x0', 0):9.3f} {coef('x0', 1):9.3f} "
          f"{coef('x2', 2):9.3f} {coef('x0 x2', 1):9.3f} {coef('x0 x1', 2):9.3f}")

# %% [markdown]
# Up to **1% noise** on the state the recovery is essentially perfect: still exactly seven
# terms, $\sigma = 9.983$, $\rho = 27.955$. At 5% it breaks — an **eighth, spurious term**
# appears and $\rho$ drops to 25.378, a 9% error.
#
# The bottleneck is not the sparse regression. It is the step before it: $\dot{\mathbf{x}}$
# comes from a central difference, which amplifies noise by $1/(2\Delta t) = 250$ here. That
# is why the SINDy literature spends its effort on better derivative estimates — total
# variation regularised derivatives, smoothing splines, or the weak formulation that
# integrates instead of differentiating.
#
# ### A case where the answer is checkable at a glance

# %%
damped = lambda s: np.array([s[1], -2.0 * s[0] - 0.3 * s[1]])
traj_osc = integrate_rk4(damped, np.array([1.0, 0.0]), 0.01, 3000)
xi_osc, names_osc = run_sindy(traj_osc, 0.01, threshold=0.05, degree=3)
print("damped oscillator  x'' + 0.3 x' + 2 x = 0,  given only x(t) and v(t):")
print("   true:      dx0/dt = +1.000 x1   |   dx1/dt = -2.000 x0 -0.300 x1")
print("   recovered: " + "   |   ".join(format_equations(xi_osc, names_osc,
                                                         ["dx0/dt", "dx1/dt"])))
print(f"   {sparsity(xi_osc)} terms from a degree-3 library of {len(names_osc)} candidates "
      f"(true = 3)")

# %% [markdown]
# Three terms out of ten candidates, coefficients exact to three decimals. Note the degree-3
# library contains $x_0^3$, $x_0^2 x_1$ and so on, all of which could have absorbed some of
# the fit — and all of which came back as exactly zero, not as small numbers. That is what
# the thresholding buys: a result that is *sparse*, not merely *mostly small*.
#
# ### Comparison
#
# | | PINN (§4–§7) | SINDy (§8) |
# |---|---|---|
# | You know | the equation | the data |
# | You want | the solution | **the equation** |
# | Output | a network | **a readable formula** |
# | Needs the library to contain the answer | — | **yes, or it fails silently** |
# | Solver | nonlinear, iterative, no guarantee | **least squares — convex** |
# | Cost | seconds to hours | **milliseconds** |
# | Noise tolerance | good (the PDE regularises) | poor (differentiation amplifies) |
# | Error estimate | none | residual, and the coefficients' own variance |
#
# The last row of the body is SINDy's real limitation and it mirrors the PINN's: if the true
# equation is not in the span of the library, SINDy returns the best sparse fit from what
# *was* in the library, confidently and with no indication that anything is missing. Both
# methods are honest only about the hypothesis you gave them.

# %% [markdown]
# ## 9. Exercises
#
# 1. §7c failed at $\nu = 0.003$. Implement **residual-based adaptive sampling**: train,
#    evaluate the residual on a dense candidate set, add the worst points to the collocation
#    set, retrain. How much of the seven orders of magnitude does that recover, and how does
#    the final point distribution compare with the layer width?
# 2. Extend the PINN to the time-dependent heat equation on $(x,t) \in [0,1]^2$, with the
#    initial condition as a third loss term. Compare against `12`'s Crank-Nicolson solver on
#    accuracy, wall time, and — the interesting one — what happens when you ask each for the
#    solution at $t = 10$ having trained or marched to $t = 1$.
# 3. SINDy on data you did not generate: take the Lennard-Jones trajectory from `06` and try
#    to recover Newton's second law with a library of powers of $r$. What does it find, and
#    what does that tell you about the library-completeness problem in the §8 table?
# 4. §8 used central differences for $\dot{\mathbf{x}}$. Replace them with the **weak
#    formulation** — multiply by a test function and integrate by parts, so the data is
#    integrated rather than differentiated — and repeat the noise sweep. Where does the 5%
#    breakdown move to?
#
# ## 10. References
#
# - Klimo, *Počítačová fyzika 1*, lecture 10 (`refs/2025/lekce10.pptx`) — the PINN and SINDy
#   sections, and the further reading this notebook's structure follows.
# - Raissi, Perdikaris, Karniadakis, *Physics-informed neural networks: a deep learning
#   framework for solving forward and inverse problems involving nonlinear partial
#   differential equations*, J. Comput. Phys. 378 (2019) 686 — the method, the Adam-then-
#   L-BFGS recipe, and the inverse problem of §7a.
# - Karniadakis et al., *Physics-informed machine learning*, Nature Reviews Physics 3 (2021)
#   422 — the survey the slides link to.
# - Krishnapriyan, Gholami, Zhe, Kirby, Mahoney, *Characterizing possible failure modes in
#   physics-informed neural networks*, NeurIPS 2021 — §7b and §7c, in detail and with cures.
# - Wang, Teng, Perdikaris, *Understanding and mitigating gradient flow pathologies in
#   physics-informed neural networks*, SIAM J. Sci. Comput. 43 (2021) A3055 — the loss
#   weighting of §7b.
# - Brunton, Proctor, Kutz, *Discovering governing equations from data by sparse
#   identification of nonlinear dynamical systems*, PNAS 113 (2016) 3932 — SINDy.
# - Chen, Liu, Sun, *Physics-informed learning of governing equations from scarce data*,
#   Nature Communications 12 (2021) 6136 — the paper linked from the slides.
# - Baker et al., *Workshop report on basic research needs for scientific machine learning*,
#   USDOE 2019 — on the error-estimate gap of §7d.
# - Implementation: `shared/cfphys/ml/pinn.py`, `shared/cfphys/ml/sindy.py`.
