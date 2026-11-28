"""Physics-informed neural networks: put the PDE residual in the loss function.

A PINN represents the solution u(x) by a network and trains it so that the PDE residual
is small at a set of *collocation points*. Nothing is discretised: there is no mesh, no
stencil and no linear system. The derivatives in the residual come from automatic
differentiation of the network with respect to its own inputs, which is the one thing the
hand-written backward pass of nn.py cannot do.

This needs torch, which is the optional `ml` extra: `uv sync --extra ml`.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as tnn

torch.set_default_dtype(torch.float64)      # PDE residuals need the precision


class PINN(tnn.Module):
    """A plain MLP, with tanh activations because the residual needs smooth derivatives."""

    def __init__(self, sizes=(1, 32, 32, 1), activation=tnn.Tanh, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        layers = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            layers += [tnn.Linear(n_in, n_out), activation()]
        self.net = tnn.Sequential(*layers[:-1])          # no activation on the output
        self.sizes = tuple(sizes)

    def forward(self, x):
        return self.net(x)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """dy/dx for a scalar-valued y, keeping the graph so it can be differentiated again."""
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                               create_graph=True)[0]


def derivatives(net: PINN, x: torch.Tensor, order: int = 2):
    """[u, u', u'', ...] at x, each term differentiable again."""
    out = [net(x)]
    for _ in range(order):
        out.append(grad(out[-1], x))
    return out


def train_pinn(net: PINN, residual_fn, x_colloc: torch.Tensor, bc_fn=None,
               data_fn=None, steps: int = 5000, lr: float = 1e-3,
               w_pde: float = 1.0, w_bc: float = 1.0, w_data: float = 1.0,
               lbfgs_steps: int = 0, record_every: int = 100, extra_params=None):
    """Minimise w_pde |residual|^2 + w_bc |boundary|^2 + w_data |data|^2.

    The weights are the PINN's central practical problem: the three terms have different
    units and different magnitudes, and nothing determines their relative size. See
    notebook 23 S7.

    `extra_params` is an iterable of tensors to optimise alongside the network - which is
    how an inverse problem recovers an unknown coefficient.
    """
    params = list(net.parameters()) + list(extra_params or [])
    opt = torch.optim.Adam(params, lr=lr)
    history = {"step": [], "total": [], "pde": [], "bc": [], "data": []}

    def closure():
        opt.zero_grad(set_to_none=True)
        x = x_colloc.clone().requires_grad_(True)
        l_pde = torch.mean(residual_fn(net, x) ** 2)
        l_bc = bc_fn(net) if bc_fn is not None else torch.zeros(())
        l_data = data_fn(net) if data_fn is not None else torch.zeros(())
        total = w_pde * l_pde + w_bc * l_bc + w_data * l_data
        total.backward()
        return total, l_pde, l_bc, l_data

    for k in range(steps):
        total, l_pde, l_bc, l_data = closure()
        opt.step()
        if k % record_every == 0 or k == steps - 1:
            history["step"].append(k)
            history["total"].append(float(total.detach()))
            history["pde"].append(float(l_pde.detach()))
            history["bc"].append(float(l_bc.detach() if torch.is_tensor(l_bc) else l_bc))
            history["data"].append(float(l_data.detach() if torch.is_tensor(l_data) else l_data))

    if lbfgs_steps:
        # Adam gets into the right basin; L-BFGS uses curvature to finish the job, and is
        # what makes the difference between 1e-3 and 1e-6 on a smooth problem.
        lb = torch.optim.LBFGS(params, max_iter=lbfgs_steps, history_size=50,
                               tolerance_grad=1e-14, tolerance_change=1e-16,
                               line_search_fn="strong_wolfe")

        def lb_closure():
            total, *_ = closure()
            return total

        lb.step(lb_closure)
        total, l_pde, l_bc, l_data = closure()
        history["step"].append(history["step"][-1] + lbfgs_steps)
        history["total"].append(float(total.detach()))
        history["pde"].append(float(l_pde.detach()))
        history["bc"].append(float(l_bc.detach() if torch.is_tensor(l_bc) else l_bc))
        history["data"].append(float(l_data.detach() if torch.is_tensor(l_data) else l_data))
    return history


def collocation(a: float, b: float, n: int, kind: str = "uniform", seed: int = 0):
    """Collocation points on [a, b]. A PINN has no mesh, only these."""
    if kind == "uniform":
        x = np.linspace(a, b, n)
    elif kind == "random":
        x = np.random.default_rng(seed).uniform(a, b, n)
    elif kind == "chebyshev":
        x = 0.5 * (a + b) + 0.5 * (b - a) * np.cos(np.pi * (np.arange(n) + 0.5) / n)
    else:
        raise ValueError(f"unknown collocation kind {kind!r}")
    return torch.tensor(np.sort(x).reshape(-1, 1))


def hard_bc(net: PINN, a: float, b: float, ua: float, ub: float):
    """Impose u(a) = ua, u(b) = ub exactly, by construction rather than by penalty.

    u(x) = line(x) + (x - a)(b - x) * N(x) satisfies the boundary conditions for *any*
    network, so the boundary loss term disappears along with its weight.
    """
    def u(x):
        line = ua + (ub - ua) * (x - a) / (b - a)
        return line + (x - a) * (b - x) * net(x)
    return u


def l2_error(u_fn, exact_fn, a: float, b: float, n: int = 2001) -> float:
    """Relative L2 error of a callable solution against an analytic one."""
    x = torch.linspace(a, b, n).reshape(-1, 1)
    with torch.no_grad():
        num = u_fn(x).detach().numpy().ravel()
    ex = exact_fn(x.numpy().ravel())
    return float(np.sqrt(np.mean((num - ex) ** 2) / np.mean(ex ** 2)))
