"""A multilayer perceptron written out by hand in numpy: forward, backward, optimisers.

Nothing here is meant to compete with torch. The point is that backpropagation is the
chain rule applied to a composition of affine maps and pointwise functions, and that it
can be checked against finite differences to ten digits - which is what notebook 22 does
before trusting any of it.
"""

from __future__ import annotations

import numpy as np

# (activation, derivative-in-terms-of-the-pre-activation)
ACTIVATIONS = {
    "linear": (lambda z: z, lambda z: np.ones_like(z)),
    "relu": (lambda z: np.maximum(z, 0.0), lambda z: (z > 0.0).astype(z.dtype)),
    "sigmoid": (lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500))),
                lambda z: (lambda s: s * (1.0 - s))(1.0 / (1.0 + np.exp(-np.clip(z, -500, 500))))),
    "tanh": (np.tanh, lambda z: 1.0 - np.tanh(z) ** 2),
}


class MLP:
    """Fully connected network. `sizes` is [n_in, h1, ..., n_out]."""

    def __init__(self, sizes, activation: str = "tanh", output: str = "linear",
                 seed: int = 0, init: str = "glorot"):
        self.sizes = list(sizes)
        self.activation = activation
        self.output = output
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for n_in, n_out in zip(self.sizes[:-1], self.sizes[1:]):
            if init == "glorot":
                scale = np.sqrt(2.0 / (n_in + n_out))      # keeps variance stable both ways
            elif init == "he":
                scale = np.sqrt(2.0 / n_in)                # the right one for relu
            else:
                scale = float(init)
            self.W.append(rng.normal(0.0, scale, (n_in, n_out)))
            self.b.append(np.zeros(n_out))

    @property
    def n_params(self) -> int:
        return sum(w.size + bb.size for w, bb in zip(self.W, self.b))

    def forward(self, X: np.ndarray):
        """Returns (output, cache). The cache holds what backward needs and nothing else."""
        a = np.atleast_2d(X)
        zs, as_ = [], [a]
        n_layers = len(self.W)
        for k, (w, bb) in enumerate(zip(self.W, self.b)):
            z = a @ w + bb
            name = self.output if k == n_layers - 1 else self.activation
            a = ACTIVATIONS[name][0](z)
            zs.append(z)
            as_.append(a)
        return a, (zs, as_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[0]

    def backward(self, cache, d_out: np.ndarray, weight_decay: float = 0.0):
        """Gradients of the loss w.r.t. every W and b, given dL/d(output)."""
        zs, as_ = cache
        n_layers = len(self.W)
        gW = [None] * n_layers
        gb = [None] * n_layers
        delta = d_out
        for k in range(n_layers - 1, -1, -1):
            name = self.output if k == n_layers - 1 else self.activation
            delta = delta * ACTIVATIONS[name][1](zs[k])      # through the nonlinearity
            gW[k] = as_[k].T @ delta + weight_decay * self.W[k]
            gb[k] = delta.sum(axis=0)
            delta = delta @ self.W[k].T                      # through the affine map
        return gW, gb

    def get_params(self) -> np.ndarray:
        return np.concatenate([p.ravel() for p in self.W + self.b])

    def set_params(self, flat: np.ndarray) -> None:
        i = 0
        for store in (self.W, self.b):
            for k, p in enumerate(store):
                store[k] = flat[i:i + p.size].reshape(p.shape)
                i += p.size


# --------------------------------------------------------------------------------------
# Losses: each returns (value, dL/d(prediction)).

def mse(pred: np.ndarray, target: np.ndarray):
    diff = pred - np.atleast_2d(target)
    return float(np.mean(diff ** 2)), 2.0 * diff / diff.size


def binary_cross_entropy(pred: np.ndarray, target: np.ndarray, eps: float = 1e-12):
    t = np.atleast_2d(target)
    p = np.clip(pred, eps, 1.0 - eps)
    value = float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))
    return value, (-(t / p) + (1 - t) / (1 - p)) / t.size


LOSSES = {"mse": mse, "bce": binary_cross_entropy}


# --------------------------------------------------------------------------------------
# Optimisers. Each keeps its own state and applies one update in place.

class SGD:
    """Plain gradient descent. The baseline everything else is measured against."""

    name = "sgd"

    def __init__(self, lr: float = 0.1):
        self.lr = lr

    def step(self, model: MLP, gW, gb) -> None:
        for k in range(len(model.W)):
            model.W[k] -= self.lr * gW[k]
            model.b[k] -= self.lr * gb[k]


class Momentum:
    """SGD with a running average of the gradient: damps oscillation across a narrow valley."""

    name = "momentum"

    def __init__(self, lr: float = 0.1, beta: float = 0.9):
        self.lr, self.beta = lr, beta
        self.vW = self.vb = None

    def step(self, model: MLP, gW, gb) -> None:
        if self.vW is None:
            self.vW = [np.zeros_like(w) for w in model.W]
            self.vb = [np.zeros_like(b) for b in model.b]
        for k in range(len(model.W)):
            self.vW[k] = self.beta * self.vW[k] + (1 - self.beta) * gW[k]
            self.vb[k] = self.beta * self.vb[k] + (1 - self.beta) * gb[k]
            model.W[k] -= self.lr * self.vW[k]
            model.b[k] -= self.lr * self.vb[k]


class Adam:
    """Per-parameter step size from the ratio of the first to the second gradient moment."""

    name = "adam"

    def __init__(self, lr: float = 0.01, b1: float = 0.9, b2: float = 0.999,
                 eps: float = 1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = self.v = None
        self.t = 0

    def step(self, model: MLP, gW, gb) -> None:
        params = model.W + model.b
        grads = list(gW) + list(gb)
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        for k, (p, g) in enumerate(zip(params, grads)):
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g ** 2
            m_hat = self.m[k] / (1 - self.b1 ** self.t)      # bias correction
            v_hat = self.v[k] / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


OPTIMISERS = {"sgd": SGD, "momentum": Momentum, "adam": Adam}


# --------------------------------------------------------------------------------------

def train(model: MLP, X: np.ndarray, y: np.ndarray, optimiser=None, loss: str = "mse",
          epochs: int = 1000, batch_size: int | None = None, weight_decay: float = 0.0,
          seed: int = 0, X_val=None, y_val=None, record_every: int = 1):
    """Fit the model. Returns a history dict of the recorded losses.

    With batch_size=None this is full-batch gradient descent, which is deterministic and
    what every convergence claim in notebook 22 is measured on.
    """
    optimiser = optimiser or SGD()
    loss_fn = LOSSES[loss]
    rng = np.random.default_rng(seed)
    X = np.atleast_2d(X)
    y = np.atleast_2d(y)
    n = len(X)
    history = {"epoch": [], "train": [], "val": []}
    for epoch in range(epochs):
        order = rng.permutation(n) if batch_size else np.arange(n)
        bs = batch_size or n
        for start in range(0, n, bs):
            idx = order[start:start + bs]
            pred, cache = model.forward(X[idx])
            _, d_out = loss_fn(pred, y[idx])
            gW, gb = model.backward(cache, d_out, weight_decay)
            optimiser.step(model, gW, gb)
        if epoch % record_every == 0 or epoch == epochs - 1:
            history["epoch"].append(epoch)
            history["train"].append(loss_fn(model.predict(X), y)[0])
            history["val"].append(loss_fn(model.predict(X_val), y_val)[0]
                                  if X_val is not None else np.nan)
    return history


def gradient_check(model: MLP, X: np.ndarray, y: np.ndarray, loss: str = "mse",
                   eps: float = 1e-6) -> float:
    """Largest relative disagreement between backprop and a central finite difference.

    This is the only test that matters for a hand-written backward pass: if it passes at
    1e-8 the gradients are right, and if it does not, nothing downstream means anything.
    """
    loss_fn = LOSSES[loss]
    pred, cache = model.forward(X)
    _, d_out = loss_fn(pred, y)
    gW, gb = model.backward(cache, d_out)
    analytic = np.concatenate([g.ravel() for g in list(gW) + list(gb)])

    flat = model.get_params().copy()
    numeric = np.empty_like(flat)
    for i in range(len(flat)):
        up, dn = flat.copy(), flat.copy()
        up[i] += eps
        dn[i] -= eps
        model.set_params(up)
        l_up = loss_fn(model.predict(X), y)[0]
        model.set_params(dn)
        l_dn = loss_fn(model.predict(X), y)[0]
        numeric[i] = (l_up - l_dn) / (2 * eps)
    model.set_params(flat)
    scale = np.maximum(np.abs(analytic) + np.abs(numeric), 1e-12)
    return float(np.max(np.abs(analytic - numeric) / scale))


def perceptron_fit(X: np.ndarray, y: np.ndarray, epochs: int = 100, lr: float = 1.0,
                   seed: int = 0):
    """Rosenblatt's 1958 perceptron: a step activation and the original update rule.

    Returns (w, b, accuracy_history). It converges in finite time if and only if the data
    are linearly separable - notebook 22 S7 uses XOR to show what happens when they are not.
    """
    rng = np.random.default_rng(seed)
    X = np.atleast_2d(X)
    y = np.asarray(y).ravel()
    w = rng.normal(0.0, 0.1, X.shape[1])
    b = 0.0
    acc = []
    for _ in range(epochs):
        for i in rng.permutation(len(X)):
            pred = 1.0 if X[i] @ w + b > 0.0 else 0.0
            err = y[i] - pred
            w += lr * err * X[i]
            b += lr * err
        acc.append(float(np.mean(((X @ w + b) > 0.0).astype(float) == y)))
    return w, b, np.array(acc)
