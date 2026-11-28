# %% [markdown]
# # 22 — Neural networks from the perceptron up
#
# **What this is for.** Every method in notebooks `12`–`21` started from an equation and
# discretised it. This part of the collection starts from *data* instead, and the question
# changes: not "how do I solve this equation accurately" but "what function is consistent
# with what I measured".
#
# A neural network is a parametrised family of functions plus a procedure for fitting the
# parameters. That is all it is. The procedure is gradient descent, the gradients come from
# the chain rule, and everything in this notebook is written out in numpy so there is no
# framework hiding either part. Notebook `23` brings in `torch` once automatic
# differentiation is genuinely needed.
#
# The notebook's main finding is one that introductory treatments usually skip, and it is
# measured in §6: **the universal approximation theorem is about what a network can
# represent, not about what gradient descent will find.** A randomly initialised hidden
# layer plus one linear solve beats 20,000 epochs of Adam by five orders of magnitude on the
# same architecture.
#
# **Read before:** `01_math_toolkit` §3 (the chain rule, Jacobians), `05_chaos_nonlinear` §2
# (why a nonlinear map's behaviour is not obvious from its form).
# **Next:** `23_pinns` puts the governing equation back into the loss function.

# %%
import time

import numpy as np
import matplotlib.pyplot as plt

from cfphys.ml import (ACTIVATIONS, OPTIMISERS, Adam, MLP, Momentum, SGD, gradient_check,
                       mse, perceptron_fit, train)
from cfphys.util import use_style

use_style()

# %% [markdown]
# ## 2. Theory
#
# ### The perceptron
#
# Rosenblatt's 1958 unit: a weighted sum, a bias, and a threshold.
#
# $$\hat y = g\!\left(\mathbf{w}\cdot\mathbf{x} + b\right),
# \qquad g(z) = \begin{cases}1 & z > 0\\ 0 & z \le 0\end{cases}$$
#
# Its update rule is the one thing in machine learning with a clean theorem attached: if the
# data are **linearly separable**, repeatedly applying
#
# $$\mathbf{w} \leftarrow \mathbf{w} + \eta\,(y - \hat y)\,\mathbf{x}$$
#
# converges in a finite number of steps. If they are not, it never converges and never says
# so. §7 shows that happening on three lines of data.
#
# ### Stacking them
#
# A layer applies an affine map and then a pointwise nonlinearity:
#
# $$\mathbf{a}^{(k)} = \sigma\!\left(W^{(k)}\mathbf{a}^{(k-1)} + \mathbf{b}^{(k)}\right)$$
#
# The nonlinearity is the whole point. Without it the composition of affine maps is affine,
# so a hundred layers compute exactly what one layer computes. Common choices:
#
# | $\sigma$ | $\sigma(z)$ | $\sigma'(z)$ | Note |
# |---|---|---|---|
# | sigmoid | $1/(1+e^{-z})$ | $\sigma(1-\sigma)$ | $\sigma' \le 1/4$ — see §7b |
# | tanh | $\tanh z$ | $1 - \tanh^2 z$ | zero-centred, $\sigma' \le 1$ |
# | ReLU | $\max(z, 0)$ | $\mathbb{1}[z>0]$ | cheap, $\sigma'$ is 0 or 1 exactly |
#
# ### Backpropagation is the chain rule, stored
#
# For a loss $L$, the gradient with respect to the weights of layer $k$ needs
# $\delta^{(k)} = \partial L/\partial \mathbf{z}^{(k)}$. Working backwards from the output:
#
# $$\delta^{(k)} = \left(\delta^{(k+1)} W^{(k+1)\top}\right) \odot
# \sigma'\!\left(\mathbf{z}^{(k)}\right),
# \qquad
# \frac{\partial L}{\partial W^{(k)}} = \mathbf{a}^{(k-1)\top}\delta^{(k)},
# \qquad
# \frac{\partial L}{\partial \mathbf{b}^{(k)}} = \sum \delta^{(k)}$$
#
# Two facts follow from the shape of these formulae, and both matter:
#
# 1. The cost of the backward pass is about the same as the forward pass. Gradients of a
#    function of $N$ parameters cost $\mathcal{O}(1)$ function evaluations, not
#    $\mathcal{O}(N)$ as finite differences would. This is **reverse-mode automatic
#    differentiation**, and it is the reason deep learning is computationally possible.
# 2. $\delta$ is multiplied by $\sigma'$ once per layer on the way back. If $\sigma' < 1$
#    typically, the product shrinks geometrically with depth — the **vanishing gradient**
#    problem, measured in §7b.
#
# ### Initialisation
#
# If the weights are too small the signal dies going forward; too large and it saturates.
# **Glorot**: $\mathrm{Var}(W) = 2/(n_{\text{in}} + n_{\text{out}})$, which balances both
# directions. **He**: $\mathrm{Var}(W) = 2/n_{\text{in}}$, correct for ReLU because it zeroes
# half its inputs.
#
# ### Optimisers
#
# $$\text{SGD:}\quad \theta \leftarrow \theta - \eta\, g$$
#
# $$\text{Momentum:}\quad v \leftarrow \beta v + (1-\beta) g, \qquad
# \theta \leftarrow \theta - \eta\, v$$
#
# $$\text{Adam:}\quad \hat m = \frac{\beta_1 m + (1-\beta_1)g}{1 - \beta_1^t},\quad
# \hat v = \frac{\beta_2 v + (1-\beta_2)g^2}{1 - \beta_2^t},\quad
# \theta \leftarrow \theta - \eta\,\frac{\hat m}{\sqrt{\hat v} + \epsilon}$$
#
# Adam gives every parameter its own effective step size, taken from the ratio of the
# gradient's first to second moment. §5 measures what that is worth.
#
# ### Overfitting
#
# A network with more parameters than data points can interpolate the training set exactly,
# noise included, and be useless elsewhere. The symptom is the **training loss falling while
# the validation loss rises**. $L_2$ weight decay adds $\lambda\|\theta\|^2$ to the loss,
# which in the gradient is just $+\lambda\theta$ — one term in `backward`.

# %% [markdown]
# ## 3. The core algorithm
#
# The forward pass and the backward pass, as `cfphys.ml.MLP` implements them:
#
# ```python
# def forward(self, X):
#     a, zs, as_ = X, [], [X]
#     for k, (w, b) in enumerate(zip(self.W, self.b)):
#         z = a @ w + b
#         a = ACTIVATIONS[self.output if k == last else self.activation][0](z)
#         zs.append(z); as_.append(a)
#     return a, (zs, as_)
#
# def backward(self, cache, d_out, weight_decay=0.0):
#     zs, as_ = cache
#     delta = d_out
#     for k in range(len(self.W) - 1, -1, -1):
#         delta = delta * ACTIVATIONS[...][1](zs[k])     # through the nonlinearity
#         gW[k] = as_[k].T @ delta + weight_decay * self.W[k]
#         gb[k] = delta.sum(axis=0)
#         delta = delta @ self.W[k].T                    # through the affine map
#     return gW, gb
# ```
#
# Nine lines. Note the symmetry: `forward` does `a @ w`, `backward` does `delta @ w.T`.
#
# ## 4. First: is the gradient right?
#
# A hand-written backward pass is the easiest thing in numerical computing to get subtly
# wrong, and a wrong gradient still *trains* — just to the wrong place, slowly. So before
# anything else, check it against central finite differences. The expected agreement for
# $\epsilon = 10^{-6}$ is around $10^{-8}$: truncation error is
# $\mathcal{O}(\epsilon^2) = 10^{-12}$ and round-off is
# $\mathcal{O}(\epsilon_{\text{machine}}/\epsilon) = 10^{-10}$.

# %%
rng = np.random.default_rng(1)
print(f"{'architecture':16s} {'activation':11s} {'params':>7s} {'max rel. error':>16s}")
for sizes, act in (([2, 4, 1], "tanh"), ([3, 8, 8, 2], "tanh"),
                   ([3, 8, 8, 2], "relu"), ([2, 16, 1], "sigmoid")):
    model = MLP(sizes, activation=act, seed=3)
    X = rng.normal(size=(7, sizes[0]))
    y = rng.normal(size=(7, sizes[-1]))
    print(f"{str(sizes):16s} {act:11s} {model.n_params:7d} "
          f"{gradient_check(model, X, y):16.3e}")

# %% [markdown]
# Between $10^{-9}$ and $10^{-7}$ across four architectures including a two-hidden-layer
# ReLU network. The gradients are right, and everything below rests on that.
#
# This check costs one function evaluation per parameter, so it is only affordable on tiny
# networks — which is exactly why you do it on a tiny network and then trust the same code
# on a large one.
#
# ## 5. Minimal example: XOR, and what one layer cannot do

# %%
X_log = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
targets = {"AND": np.array([0.0, 0.0, 0.0, 1.0]),
           "OR": np.array([0.0, 1.0, 1.0, 1.0]),
           "XOR": np.array([0.0, 1.0, 1.0, 0.0])}

print("Rosenblatt's perceptron, 200 epochs:")
for name, y_log in targets.items():
    _, _, acc = perceptron_fit(X_log, y_log, epochs=200)
    sep = "linearly separable" if name != "XOR" else "NOT separable"
    print(f"  {name:4s} ({sep:18s}): final accuracy {acc[-1]:.2f}, best ever {acc.max():.2f}")

print("\nan MLP with a hidden layer, trained with Adam on cross-entropy:")
for h in (1, 2, 3, 8):
    model = MLP([2, h, 1], activation="tanh", output="sigmoid", seed=5)
    train(model, X_log, targets["XOR"].reshape(-1, 1), optimiser=Adam(lr=0.08),
          loss="bce", epochs=3000)
    pred = model.predict(X_log).ravel()
    print(f"  [2, {h}, 1]: accuracy {np.mean((pred > 0.5) == (targets['XOR'] > 0.5)):.2f}"
          f"   outputs {np.round(pred, 3)}")

# %% [markdown]
# The perceptron learns AND and OR perfectly and tops out at 75% on XOR — it cannot do
# better, because no single straight line separates $\{(0,1),(1,0)\}$ from
# $\{(0,0),(1,1)\}$. Its final accuracy is 0.50, *worse* than its best ever 0.75: with
# non-separable data the update rule never settles and keeps cycling.
#
# **Two hidden units are enough and one is not.** With $h = 1$ the network reaches 75%, the
# same ceiling as the perceptron — a single hidden unit followed by a monotone output is
# still a single decision boundary. With $h = 2$ it returns exactly $[0, 1, 1, 0]$.
#
# This is the 1969 Minsky-Papert objection and the reason the field stalled for a decade.
# The answer was not a better learning rule for one layer; it was more layers, plus a way to
# get gradients through them.
#
# ## 6. Convergence: representability is not findability

# %%
xs = np.linspace(-1.0, 1.0, 200).reshape(-1, 1)
ys = np.sin(np.pi * xs)


def least_squares_output(model, X, y):
    """Freeze the hidden layer; solve the output layer exactly. This is the best error
    achievable with that particular set of hidden features."""
    H = ACTIVATIONS[model.activation][0](X @ model.W[0] + model.b[0])
    A = np.hstack([H, np.ones((len(H), 1))])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(np.sqrt(np.mean((A @ coef - y) ** 2))), A @ coef


print("fit sin(pi x): the same architecture, three ways of choosing the weights")
print(f"{'h':>4s} {'params':>7s} {'Adam, 20k epochs':>18s} {'LS output, trained':>20s} "
      f"{'LS output, RANDOM':>19s}")
curves = {}
for h in (2, 4, 8, 16, 32, 64):
    trained = MLP([1, h, 1], activation="tanh", seed=7)
    e_random, _ = least_squares_output(MLP([1, h, 1], activation="tanh", seed=7), xs, ys)
    train(trained, xs, ys, optimiser=Adam(lr=0.001), epochs=20000, record_every=20000)
    e_gd = float(np.sqrt(np.mean((trained.predict(xs) - ys) ** 2)))
    e_ls, fit_ls = least_squares_output(trained, xs, ys)
    curves[h] = (e_gd, e_ls, e_random)
    print(f"{h:4d} {trained.n_params:7d} {e_gd:18.3e} {e_ls:20.3e} {e_random:19.3e}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
hs = sorted(curves)
for idx, (label, style) in enumerate((("Adam, 20k epochs", "o-"),
                                      ("exact output layer, trained hidden", "s-"),
                                      ("exact output layer, random hidden", "^-"))):
    axes[0].loglog(hs, [curves[h][idx] for h in hs], style, label=label)
axes[0].set(xlabel="hidden units", ylabel="rms error",
            title="the architecture was never the bottleneck")
axes[0].legend(fontsize=8)

model16 = MLP([1, 16, 1], activation="tanh", seed=7)
train(model16, xs, ys, optimiser=Adam(lr=0.001), epochs=20000, record_every=20000)
_, ls_fit = least_squares_output(MLP([1, 16, 1], activation="tanh", seed=7), xs, ys)
axes[1].plot(xs, ys, "k-", lw=3, alpha=0.3, label=r"$\sin(\pi x)$")
axes[1].plot(xs, model16.predict(xs), "C0-", lw=1.3, label="Adam, 20k epochs")
axes[1].plot(xs, ls_fit, "C2--", lw=1.3, label="random hidden + linear solve")
axes[1].set(xlabel="x", title="h = 16: both look fine, one is $10^5$ times better")
axes[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# This is the most important measurement in the notebook.
#
# At $h = 16$: gradient descent reaches $1.1\times10^{-3}$ after 20,000 Adam epochs. Freeze
# that *same trained* hidden layer and solve the output layer by least squares and the error
# drops to $2.9\times10^{-8}$ — **38,000 times better**, from the hidden features gradient
# descent had already found. And a **randomly initialised, never-trained** hidden layer with
# an exactly-solved output layer gives $1.2\times10^{-8}$, **94,000 times better** than
# training.
#
# Several things follow.
#
# - The universal approximation theorem is not wrong — the network really can represent
#   $\sin(\pi x)$ to $10^{-8}$ with 16 tanh units. **Gradient descent simply never finds
#   it.** The error plateau at $\sim10^{-3}$ from $h = 4$ onwards is an optimisation floor,
#   not an approximation floor, and no amount of extra width moves it.
# - An error curve that stops improving with model size is therefore ambiguous. It may mean
#   the model cannot represent the target, or that the optimiser cannot find the
#   representation. Those have opposite remedies, and only the second one is happening here.
# - The random-features result is a real method: fix the hidden layer, solve the last layer
#   linearly. It is called a **random feature model** or an *extreme learning machine*, it
#   has a convex objective and no learning rate, and for small smooth regression problems it
#   is often simply better. It stops working when the input dimension is high enough that
#   random directions no longer span anything useful — which is where deep learning earns
#   its keep.
# - At $h = 2$ the random hidden layer is *worse* ($6.5\times10^{-2}$ against
#   $1.7\times10^{-2}$). Random features need enough of them before they span the target.
#
# ## 7. Failure modes
#
# ### 7a. Optimiser choice is worth orders of magnitude
#
# Each optimiser at its own best learning rate, so the comparison is about the algorithm and
# not about one tuning choice.

# %%
print(f"{'optimiser':11s} {'best lr':>8s} {'final mse':>12s} {'epochs to mse 1e-3':>20s}")
histories = {}
for name, lr_grid in (("sgd", (1.0, 0.3, 0.1, 0.03)),
                      ("momentum", (0.3, 0.1, 0.03, 0.01)),
                      ("adam", (0.05, 0.02, 0.005, 0.001))):
    best = None
    for lr in lr_grid:
        model = MLP([1, 16, 1], activation="tanh", seed=7)
        with np.errstate(all="ignore"):
            hist = train(model, xs, ys, optimiser=OPTIMISERS[name](lr=lr), epochs=8000,
                         record_every=20)
        curve = np.array(hist["train"])
        if not np.all(np.isfinite(curve)):
            continue
        if best is None or curve[-1] < best[1]:
            best = (lr, curve[-1], hist)
    lr, final, hist = best
    histories[name] = hist
    reached = np.flatnonzero(np.array(hist["train"]) < 1e-3)
    print(f"{name:11s} {lr:8.3f} {final:12.3e} "
          f"{(str(hist['epoch'][reached[0]]) if len(reached) else 'never'):>20s}")

fig, ax = plt.subplots(figsize=(6.5, 4.3))
for name, hist in histories.items():
    ax.semilogy(hist["epoch"], hist["train"], lw=1.3, label=name)
ax.axhline(1e-3, color="k", ls="--", lw=1, label="mse = 1e-3")
ax.set(xlabel="epoch", ylabel="training mse", title="same network, same data, same budget")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# Adam reaches mse $10^{-3}$ in **660 epochs**, momentum takes 3,500, and SGD never gets
# there in 8,000 — its best final loss is $1.7\times10^{-3}$, nearly **400 times** Adam's
# $4.6\times10^{-6}$. Same network, same data, same gradients; the only difference is how
# the step is chosen.
#
# SGD at its *next* larger learning rate diverged to `nan` entirely, which is the other half
# of the problem: plain gradient descent has one step size for a loss surface whose curvature
# varies by orders of magnitude between directions, so it is either too slow somewhere or
# unstable somewhere else. Adam's per-parameter scaling is what removes that bind.
#
# ### 7b. Vanishing gradients
#
# An eight-layer network, gradient norms by layer, three activations.

# %%
rng_deep = np.random.default_rng(11)
X_deep = rng_deep.normal(size=(64, 8))
y_deep = rng_deep.normal(size=(64, 1))
print("|dL/dW| per layer in an 8-hidden-layer network (layer 1 = nearest the input)")
for act in ("sigmoid", "tanh", "relu"):
    model = MLP([8] + [16] * 7 + [1], activation=act, seed=2,
                init="he" if act == "relu" else "glorot")
    pred, cache = model.forward(X_deep)
    _, d_out = mse(pred, y_deep)
    gW, _ = model.backward(cache, d_out)
    norms = [float(np.linalg.norm(g)) for g in gW]
    print(f"  {act:8s} " + " ".join(f"{n:.1e}" for n in norms)
          + f"   last/first = {norms[-1] / norms[0]:.2e}")

# %% [markdown]
# With sigmoid the gradient at the first layer is $2.0\times10^{-5}$ while the last layer
# sees 3.8 — a ratio of $1.9\times10^{5}$, falling by roughly a factor of 4 per layer going
# backwards. The early layers receive essentially no learning signal, so a deep sigmoid
# network trains only its last few layers.
#
# The cause is in §2: $\delta$ is multiplied by $\sigma'$ once per layer, and the sigmoid has
# $\sigma' \le 1/4$ everywhere. Eight layers gives at most $4^{-8} \approx 10^{-5}$, which is
# what the measurement shows.
#
# tanh (ratio 1.4) and ReLU (2.2) are essentially flat, because $\sigma' \le 1$ with equality
# over a wide region for tanh and *exactly* 1 wherever ReLU is active. This single property
# is why ReLU replaced sigmoid in deep networks, and it is a numerical argument, not a
# biological one.
#
# ### 7c. Overfitting, and what regularisation trades
#
# Twelve noisy samples, a network with 1,153 parameters. It can interpolate them exactly.

# %%
rng_fit = np.random.default_rng(0)
x_train = np.sort(rng_fit.uniform(-1, 1, 12)).reshape(-1, 1)
y_train = np.sin(np.pi * x_train) + rng_fit.normal(0, 0.1, (12, 1))
x_test = np.linspace(-1, 1, 300).reshape(-1, 1)
y_test = np.sin(np.pi * x_test)

print(f"{'weight decay':>13s} {'train mse':>12s} {'test mse':>12s} {'test/train':>11s} "
      f"{'||theta||':>11s}")
fits = {}
for wd in (0.0, 1e-4, 1e-3, 1e-2, 1e-1):
    model = MLP([1, 32, 32, 1], activation="tanh", seed=4)
    hist = train(model, x_train, y_train, optimiser=Adam(lr=0.005), epochs=12000,
                 weight_decay=wd, X_val=x_test, y_val=y_test, record_every=250)
    fits[wd] = (model.predict(x_test), hist)
    print(f"{wd:13.0e} {hist['train'][-1]:12.3e} {hist['val'][-1]:12.3e} "
          f"{hist['val'][-1] / hist['train'][-1]:11.1f} "
          f"{np.linalg.norm(model.get_params()):11.2f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(x_test, y_test, "k-", lw=3, alpha=0.3, label=r"truth $\sin(\pi x)$")
axes[0].plot(x_train, y_train, "ko", ms=6, label="12 noisy samples")
for wd, colour in ((0.0, "C3"), (1e-2, "C2")):
    axes[0].plot(x_test, fits[wd][0], colour, lw=1.4, label=f"weight decay {wd:g}")
axes[0].set(xlabel="x", ylim=(-2, 2), title="1,153 parameters, 12 data points")
axes[0].legend(fontsize=8)
for wd, colour in ((0.0, "C3"), (1e-2, "C2")):
    h = fits[wd][1]
    axes[1].semilogy(h["epoch"], h["train"], colour + "-", lw=1.2,
                     label=f"train, wd {wd:g}")
    axes[1].semilogy(h["epoch"], h["val"], colour + "--", lw=1.2, label=f"test, wd {wd:g}")
axes[1].set(xlabel="epoch", ylabel="mse", title="the classic divergence")
axes[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# Unregularised, the training loss reaches $2.2\times10^{-3}$ — it has fitted the noise — and
# the test loss is $1.8\times10^{-1}$, **81 times higher**. The weight norm has grown to
# 17.6, which is the mechanism: large weights are what let a smooth family of functions
# produce sharp wiggles between data points.
#
# A weight decay of only $10^{-4}$ cuts the test error by a factor of **24**, to
# $7.4\times10^{-3}$, and holds the weight norm at 4.7. That is the best test error in the
# table — note it is *not* where the test/train ratio is smallest. The ratio reaches 1.2 at
# $10^{-2}$, where the test error is slightly worse ($1.1\times10^{-2}$): by then the network
# is no longer pretending to know more than the data support, but it has also started to
# give up a little real signal. The ratio diagnoses overfitting; it does not select the
# model.
#
# Push it to $10^{-1}$ and it underfits: training loss $1.6\times10^{-1}$, worse than the
# noise floor. There is a real optimum and it has to be found by validation, which is why
# the field has the notion of a held-out set at all.
#
# ### 7d. Everything here is a local minimum
#
# The loss surface of a neural network is not convex, and nothing in §5–§7 is guaranteed to
# be the best fit for the architecture. §6 demonstrated that concretely: the solution Adam
# converged to was $10^5$ times worse than one that exists and that a convex solver finds
# immediately.
#
# Notice also that every result in this notebook depends on `seed=`. That is not laziness —
# it is honest reporting. A single training run is one sample from a distribution over
# outcomes, and a claim based on one seed is a claim about that seed.

# %% [markdown]
# ## 8. Cost

# %%
rng_cost = np.random.default_rng(23)
X_cost = rng_cost.normal(size=(256, 8))
y_cost = rng_cost.normal(size=(256, 1))
print(f"{'width':>7s} {'params':>9s} {'ms / step':>11s} {'ns / param':>12s}")
for h in (16, 32, 64, 128, 256):
    model = MLP([8, h, h, 1], activation="tanh", seed=0)
    pred, cache = model.forward(X_cost)
    _, d_out = mse(pred, y_cost)
    model.backward(cache, d_out)
    t0 = time.perf_counter()
    for _ in range(50):
        pred, cache = model.forward(X_cost)
        _, d_out = mse(pred, y_cost)
        model.backward(cache, d_out)
    dt = (time.perf_counter() - t0) / 50
    print(f"{h:7d} {model.n_params:9d} {dt * 1e3:11.3f} {dt / model.n_params * 1e9:12.1f}")

# %% [markdown]
# Widening from 16 to 256 multiplies the parameter count by **158** and the time per step by
# only **13**. The cost per parameter falls from 259 ns to 22 ns, which means these networks
# are **overhead-dominated, not arithmetic-dominated**: each layer is a single small matrix
# multiply, and at these sizes numpy's per-call overhead dominates the floating-point work.
# This is the same regime notebook `06` §8 found for molecular dynamics below $N \approx 200$
# and notebook `04` measured directly.
#
# The asymptotic cost of a layer is $\mathcal{O}(n_{\text{batch}} \cdot n_{\text{in}} \cdot
# n_{\text{out}})$, and it does take over — just not here. A production network is large
# enough to saturate BLAS, which is precisely why GPUs help: they help with arithmetic, and
# arithmetic is not the bottleneck at this scale.
#
# | | this notebook | `torch` (`23`) |
# |---|---|---|
# | Gradients | hand-written backward pass | automatic differentiation |
# | Verified by | `gradient_check` against finite differences | the library's own tests |
# | Derivatives of the *input* | not available | **available** — which is the whole of `23` |
# | GPU | no | yes |
# | Lines of code | ~200 | ~20 |
# | What you learn | what the chain rule is doing | how to use a tool |
#
# The reason `23` switches to `torch` is the third row. A PINN needs
# $\partial^2 u/\partial x^2$ where $u$ is the network's *output* and $x$ is its *input* —
# a derivative with respect to an input, not a parameter, and taken twice. The backward pass
# here computes $\partial L/\partial \theta$ and nothing else. Extending it would mean
# writing a general autodiff engine, which is a different project.

# %% [markdown]
# ## 9. Exercises
#
# 1. §6 showed random features plus a linear solve beating gradient descent on a 1D problem.
#    Find where that stops being true: fit $\sin(\pi \sum_i x_i)$ in $d = 1, 2, 4, 8, 16$
#    dimensions with a fixed budget of hidden units, and plot the two errors against $d$.
#    This is the curse of dimensionality, and it is the argument for learning the features.
# 2. Implement `backward` for a network with a **softmax** output and cross-entropy loss.
#    The combination has a famously simple gradient, $\delta = \hat y - y$ — derive it and
#    then verify it with `gradient_check`.
# 3. §7b measured vanishing gradients. Add a **residual connection**, $\mathbf{a}^{(k)} =
#    \sigma(W\mathbf{a}^{(k-1)} + \mathbf{b}) + \mathbf{a}^{(k-1)}$, and repeat the
#    measurement with sigmoid activations. How does the $+1$ in the derivative change the
#    per-layer ratio?
# 4. Every result here used full-batch gradient descent. Switch to `batch_size=8` on §7c and
#    measure the test error across 20 seeds. Does the stochasticity act as a regulariser, or
#    just as noise?
#
# ## 10. References
#
# - Klimo, *Počítačová fyzika 1*, lecture 10 (`refs/2025/lekce10.pptx`) — the perceptron,
#   network training, optimisation and overfitting sections this notebook follows.
# - MIT 6.S191, *Introduction to Deep Learning*, http://introtodeeplearning.com — the course
#   those slides are drawn from.
# - Rosenblatt, *The perceptron: a probabilistic model for information storage and
#   organization in the brain*, Psychological Review 65 (1958) 386.
# - Minsky, Papert, *Perceptrons*, MIT Press 1969 — the XOR argument of §5.
# - Rumelhart, Hinton, Williams, *Learning representations by back-propagating errors*,
#   Nature 323 (1986) 533.
# - Cybenko, *Approximation by superpositions of a sigmoidal function*, Math. Control Signals
#   Systems 2 (1989) 303 — the theorem §6 takes apart.
# - Glorot, Bengio, *Understanding the difficulty of training deep feedforward neural
#   networks*, AISTATS 2010 — the initialisation of §2 and the measurement of §7b.
# - Kingma, Ba, *Adam: a method for stochastic optimization*, ICLR 2015.
# - Huang, Zhu, Siew, *Extreme learning machine*, Neurocomputing 70 (2006) 489 — the random
#   feature model of §6.
# - Baydin, Pearlmutter, Radul, Siskind, *Automatic differentiation in machine learning: a
#   survey*, JMLR 18 (2018) 1 — the cost argument of §2.
# - Implementation: `shared/cfphys/ml/nn.py`.
