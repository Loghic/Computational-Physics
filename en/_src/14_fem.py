# %% [markdown]
# # 14 — Finite elements and the Galerkin method
#
# **What this method is for.** Finite differences (`12`) need a structured grid. Finite
# volumes (`13`) handle unstructured meshes and conservation beautifully but struggle to go
# beyond second order in complex geometry. Finite elements take a third route: stop trying
# to satisfy the equation *pointwise* and instead satisfy it *on average against a family of
# test functions*. That change of question is what buys arbitrary geometry, arbitrary order,
# and a complete mathematical theory of the error.
#
# It is the dominant method in structural mechanics, electromagnetics and anything on a
# complicated domain — and it is the one the CF1 exam asks about by name, for the 1D Poisson
# equation.
#
# **Read before:** `01_math_toolkit` §4–§5 (derivatives, integration by parts via Gauss),
# `03_fields_continuum` §2 (Poisson's equation), `12_fdm` (for the comparison).
# **Next:** `15_fdtd_maxwell`; `17_unstructured_meshes` is where the geometric freedom
# earned here gets used.

# %%
import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from cfphys.pde import (GAUSS, assemble_poisson, hat, l2_error, shape_functions,
                        solve_poisson_fem)
from cfphys.util import observed_order, use_style

use_style()

# %% [markdown]
# ## 2. Theory
#
# ### Strong form
#
# The equation as normally written — the **strong form** — demands that
#
# $$-u''(x) = f(x) \quad \text{for every } x \in (0,1), \qquad u(0) = u(1) = 0$$
#
# This asks a lot: $u$ must be twice differentiable everywhere. If $f$ has a jump — a point
# load, a material interface — no such $u$ exists, even though the physical problem is
# perfectly sensible.
#
# ### Weak form
#
# Relax the demand. Multiply by an arbitrary **test function** $v$ that vanishes at the
# boundary, and integrate:
#
# $$-\int_0^1 u''v\,\mathrm{d}x = \int_0^1 f v\,\mathrm{d}x$$
#
# Now integrate by parts — the 1D case of Gauss's theorem from `01_math_toolkit` §5:
#
# $$\int_0^1 u'v'\,\mathrm{d}x - \underbrace{\left[u'v\right]_0^1}_{=\,0\ \text{since } v(0)=v(1)=0}
# = \int_0^1 f v\,\mathrm{d}x$$
#
# leaving the **weak form**: find $u$ with $u(0)=u(1)=0$ such that
#
# $$\boxed{\int_0^1 u'v'\,\mathrm{d}x = \int_0^1 f v\,\mathrm{d}x \quad \text{for all admissible } v}$$
#
# Three things changed, and all three matter:
#
# 1. **Only one derivative on $u$.** A continuous, piecewise-linear $u$ now qualifies —
#    its derivative is piecewise constant, which is integrable. Continuous first derivatives
#    are not required.
# 2. **The boundary term appeared explicitly.** Where $v$ does not vanish, that term encodes
#    a **natural** (Neumann) boundary condition, imposed by *omitting* it rather than by
#    modifying the matrix. Dirichlet conditions, imposed on the solution space itself, are
#    called **essential**. §7 shows what happens when they are confused.
# 3. **Pointwise became integral.** The equation holds in an averaged sense, which is exactly
#    what a measurement does anyway.
#
# ### Galerkin's choice
#
# Approximate $u$ in a finite-dimensional space spanned by basis functions $\{\phi_i\}$:
#
# $$u_h(x) = \sum_{j} u_j \phi_j(x)$$
#
# and pick the test functions. The **Galerkin** choice is to use *the same* family,
# $v = \phi_i$. Substituting gives a linear system:
#
# $$\sum_j \underbrace{\left(\int_0^1 \phi_i'\phi_j'\,\mathrm{d}x\right)}_{K_{ij}} u_j
# = \underbrace{\int_0^1 f\phi_i\,\mathrm{d}x}_{b_i}
# \qquad \Longrightarrow \qquad K\mathbf{u} = \mathbf{b}$$
#
# $K$ is the **stiffness matrix**, $\mathbf{b}$ the **load vector** — names inherited from
# structural mechanics, where this method was invented.
#
# Galerkin is not an arbitrary choice. For a symmetric positive-definite problem like this
# one it makes $u_h$ the **best possible approximation** in the energy norm: no other member
# of the space is closer. That optimality is why the method has such a clean error theory.
#
# ### Elements and assembly
#
# The basis functions are built piecewise. The simplest are the **hat functions**: $\phi_i$
# is 1 at node $i$, 0 at every other node, linear in between. Two properties make everything
# work:
#
# - **Local support.** $\phi_i$ is non-zero only on the two elements touching node $i$, so
#   $K_{ij} = 0$ unless $i$ and $j$ share an element. $K$ is sparse.
# - **Partition of unity.** $\sum_i \phi_i(x) = 1$ everywhere, so constants are represented
#   exactly.
#
# Computation proceeds element by element. On one element of width $h$, with the reference
# element $\xi \in [-1, 1]$ and $\mathrm{d}x = (h/2)\,\mathrm{d}\xi$, the local stiffness
# matrix for linear shape functions is
#
# $$K^{(e)} = \frac{1}{h}\begin{pmatrix} 1 & -1 \\ -1 & 1\end{pmatrix}$$
#
# and these are **assembled** — scattered and summed — into the global matrix. Every element
# does the same small computation regardless of where it sits or what shape it is, which is
# precisely what makes the method work on unstructured meshes.

# %% [markdown]
# ## 3. The core algorithm
#
# Assembly is the whole method. From `cfphys/pde/fem.py`:

# %%
def assemble_poisson_inline(nodes, source, n_quad=3):
    """Assemble K u = b for -u'' = f with linear elements."""
    pts, wts = GAUSS[n_quad]
    n_dof = len(nodes)
    k_mat = np.zeros((n_dof, n_dof))
    b = np.zeros(n_dof)

    for e in range(len(nodes) - 1):
        h = nodes[e + 1] - nodes[e]
        jac = 0.5 * h                                  # dx/dxi
        n_shape, dn_shape = shape_functions(1, pts)
        x_quad = nodes[e] + 0.5 * h * (pts + 1.0)
        f_quad = source(x_quad)

        for a in range(2):                             # 2 nodes per linear element
            b[e + a] += np.sum(wts * n_shape[a] * f_quad) * jac
            for c in range(2):
                k_mat[e + a, e + c] += np.sum(wts * dn_shape[a] * dn_shape[c]) / jac
    return k_mat, b


nodes_demo = np.linspace(0.0, 1.0, 5)
k_demo, b_demo = assemble_poisson_inline(nodes_demo, lambda x: np.ones_like(x))
print("global stiffness matrix for 4 linear elements, h = 0.25:\n")
print(np.round(k_demo, 3))
print(f"\nnote the (1, -2, 1)/h pattern in the interior — the same stencil as notebook 12,")
print(f"arrived at from a completely different argument.")

# %% [markdown]
# For a uniform mesh, Galerkin with linear elements reproduces the finite difference
# Laplacian exactly. On a non-uniform mesh, or in 2D on triangles, it does not — and that is
# where the generality lives.

# %% [markdown]
# ## 4. The basis functions

# %%
nodes_plot = np.linspace(0.0, 1.0, 7)
x_fine = np.linspace(0.0, 1.0, 1000)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for i in range(len(nodes_plot)):
    axes[0].plot(x_fine, hat(x_fine, nodes_plot, i), lw=1.3)
axes[0].plot(nodes_plot, np.zeros_like(nodes_plot), "k|", ms=12)
axes[0].set(xlabel="$x$", ylabel="$\\phi_i(x)$", title="Piecewise-linear hat functions")

xi = np.linspace(-1, 1, 200)
n1, _ = shape_functions(1, xi)
n2, _ = shape_functions(2, xi)
for row, style in zip(n1, ("-", "-")):
    axes[1].plot(xi, row, style, lw=1.6, color="C0")
for row in n2:
    axes[1].plot(xi, row, "--", lw=1.4, color="C3")
axes[1].axhline(0, color="k", lw=0.6)
axes[1].plot([], [], color="C0", label="linear (2 nodes)")
axes[1].plot([], [], "--", color="C3", label="quadratic (3 nodes)")
axes[1].set(xlabel="$\\xi$ on the reference element", ylabel="$N_a(\\xi)$",
            title="Shape functions")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"partition of unity, linear   : max |sum phi - 1| = "
      f"{np.abs(sum(hat(x_fine, nodes_plot, i) for i in range(len(nodes_plot))) - 1).max():.2e}")
print(f"partition of unity, reference: max |sum N - 1|   = "
      f"{max(np.abs(n1.sum(axis=0) - 1).max(), np.abs(n2.sum(axis=0) - 1).max()):.2e}")

# %% [markdown]
# ## 5. Minimal example and the sparsity it buys
#
# Solve $-u'' = \pi^2\sin(\pi x)$, $u(0) = u(1) = 0$, whose exact solution is
# $u = \sin(\pi x)$.

# %%
source = lambda x: np.pi**2 * np.sin(np.pi * x)
exact = lambda x: np.sin(np.pi * x)

nodes = np.linspace(0.0, 1.0, 9)
dof_x, u_h = solve_poisson_fem(nodes, source, order=1)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(x_fine, exact(x_fine), "k", lw=2, alpha=0.4, label="exact")
axes[0].plot(dof_x, u_h, "o-", ms=5, lw=1.3, label="FEM, 8 linear elements")
axes[0].set(xlabel="$x$", ylabel="$u$", title="Galerkin solution")
axes[0].legend(fontsize=8)

k_big, _, _ = assemble_poisson(np.linspace(0, 1, 41), source, order=1)
axes[1].spy(k_big, markersize=3)
axes[1].set(title=f"stiffness matrix, 40 elements\n{k_big.nnz} non-zeros of {k_big.shape[0]**2}")
plt.tight_layout()
plt.show()

print(f"nodal error (FEM is exact at the nodes for this problem):")
print(f"  max |u_h - u| at nodes: {np.abs(u_h - exact(dof_x)).max():.3e}")
print(f"  L2 error over the domain: {l2_error(dof_x, u_h, exact, order=1):.3e}")
print(f"\nmatrix density: {k_big.nnz / k_big.shape[0]**2:.3%}")

# %% [markdown]
# The nodal values are far more accurate than the overall $L^2$ error — a 1D phenomenon
# called **superconvergence** at the nodes. The error lives *between* nodes, where the
# straight-line interpolation cannot follow the curve.

# %% [markdown]
# ## 6. Convergence: order follows element degree
#
# The theory says $\|u - u_h\|_{L^2} = \mathcal{O}(h^{p+1})$ for degree-$p$ elements. That is
# the main reason to care about higher-order elements, and it is directly testable.

# %%
element_counts = np.array([4, 8, 16, 32, 64, 128])
hs = 1.0 / element_counts

fig, ax = plt.subplots()
print(f"{'elements':>10}{'linear L2':>14}{'quadratic L2':>16}")
errs = {}
for order in (1, 2):
    errs[order] = np.array([l2_error(*solve_poisson_fem(np.linspace(0, 1, int(nc) + 1),
                                                        source, order=order),
                                     exact, order=order)
                            for nc in element_counts])
for nc, e1, e2 in zip(element_counts, errs[1], errs[2]):
    print(f"{nc:>10}{e1:>14.3e}{e2:>16.3e}")

for order, style in ((1, "o-"), (2, "s-")):
    ax.loglog(hs, errs[order], style, label=f"degree {order}")
ax.loglog(hs, errs[1][0] * (hs / hs[0]) ** 2, "k--", lw=1, label="$\\mathcal{O}(h^2)$")
ax.loglog(hs, errs[2][0] * (hs / hs[0]) ** 3, "k:", lw=1, label="$\\mathcal{O}(h^3)$")
ax.set(xlabel="$h$", ylabel="$L^2$ error", title="Element degree sets the order")
ax.legend(fontsize=8)
plt.show()

for order in (1, 2):
    print(f"\ndegree {order}: measured L2 order {observed_order(hs, errs[order]):.3f}"
          f"   (theory {order + 1})")

# %% [markdown]
# Exactly $h^2$ and $h^3$. Note how much cheaper accuracy is with quadratic elements: 16
# quadratic elements beat 128 linear ones, with a quarter of the unknowns.

# %% [markdown]
# ## 7. Failure modes
#
# ### 7a. Under-integrating the load vector
#
# $K$ for linear elements involves products of constants and is integrated exactly by one
# Gauss point. The load vector $\int f\phi_i$ is not — its accuracy depends on $f$, and a
# quadrature rule too crude for $f$ silently caps the convergence of the whole solution.

# %%
rough_source = lambda x: np.pi**2 * np.sin(np.pi * x) * (1 + 0.6 * np.cos(9 * np.pi * x))

fig, ax = plt.subplots()
print(f"{'quadrature points':>20}{'measured L2 order':>20}{'error at h = 1/128':>22}")
for n_quad in (1, 2, 3, 4):
    errs_q = []
    for nc in element_counts:
        nodes_q = np.linspace(0, 1, int(nc) + 1)
        dof_q, u_q = solve_poisson_fem(nodes_q, rough_source, order=1, n_quad=n_quad)
        ref_x, ref_u = solve_poisson_fem(np.linspace(0, 1, 2049), rough_source,
                                         order=1, n_quad=4)
        errs_q.append(np.abs(u_q - np.interp(dof_q, ref_x, ref_u)).max())
    errs_q = np.array(errs_q)
    ax.loglog(hs, errs_q, "o-", ms=4, label=f"{n_quad}-point Gauss")
    print(f"{n_quad:>20}{observed_order(hs, errs_q):>20.3f}{errs_q[-1]:>22.3e}")
ax.loglog(hs, 1e-1 * hs**2, "k--", lw=1, label="$\\mathcal{O}(h^2)$")
ax.set(xlabel="$h$", ylabel="max nodal error vs fine reference",
       title="Too few quadrature points caps the accuracy")
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
One-point quadrature still converges — but at roughly second order where the better-integrated
# runs reach fourth, and with an error about **three thousand times larger** at the finest
# mesh. Two or more Gauss points integrate this source well enough that the quadrature stops
# mattering, and the three- and four-point results are indistinguishable.
#
# The failure mode is quiet: the solver does not become unstable and issues no warning. It
# simply converges to the right answer far more slowly than the elements are capable of, and
# a convergence study that only looked at one mesh would never notice. The rule is to
# integrate the load vector at least as accurately as the element degree requires — and more
# if the source is oscillatory.
#
# ### 7b. Confusing essential and natural boundary conditions
#
# The boundary term $[u'v]_0^1$ dropped out because $v$ vanished there. If you instead want
# $u'(0) = g$ (a Neumann condition), you *keep* the term and add $-g\,v(0)$ to the load
# vector — you must not touch the matrix. Doing it the Dirichlet way gives a different
# problem.

# %%
def solve_neumann_left(nodes, source, g, correct=True):
    """-u'' = f with u'(0) = g and u(1) = 0."""
    k_mat, b, dof_x = assemble_poisson(nodes, source, order=1)
    n_dof = len(dof_x)
    if correct:
        b[0] -= g                       # the natural condition enters the load vector
        free = np.arange(n_dof - 1)     # node 0 is now an unknown
    else:
        b[0] = g                        # wrong: treating it as if it prescribed a value
        free = np.arange(n_dof - 1)
    u = np.zeros(n_dof)
    k_free = k_mat[free][:, free]
    u[free] = spla.spsolve(k_free.tocsc(), b[free])
    return dof_x, u


g_val = 2.0
src_n = lambda x: np.zeros_like(x)                         # -u'' = 0
exact_n = lambda x: g_val * (x - 1.0)                      # u' = g, u(1) = 0

nodes_n = np.linspace(0.0, 1.0, 17)
fig, ax = plt.subplots()
ax.plot(x_fine, exact_n(x_fine), "k", lw=2, alpha=0.4, label="exact")
for correct, colour, label in ((True, "C0", "natural BC, done correctly"),
                               (False, "C3", "natural BC, imposed as if essential")):
    dx_n, u_n = solve_neumann_left(nodes_n, src_n, g_val, correct=correct)
    ax.plot(dx_n, u_n, "o-", ms=4, color=colour, lw=1.2,
            label=f"{label}  (max err {np.abs(u_n - exact_n(dx_n)).max():.3f})")
ax.set(xlabel="$x$", ylabel="$u$", title="Neumann condition: in the load vector, not the matrix")
ax.legend(fontsize=8)
plt.show()

for correct, label in ((True, "correct"), (False, "wrong")):
    dx_n, u_n = solve_neumann_left(nodes_n, src_n, g_val, correct=correct)
    slope = (u_n[1] - u_n[0]) / (dx_n[1] - dx_n[0])
    print(f"{label:>8}: u(0) = {u_n[0]:+.4f} (exact {exact_n(0.0):+.4f}),  "
          f"u'(0) ~ {slope:+.4f} (requested {g_val:+.4f})")

# %% [markdown]
# The incorrect version produces a smooth, plausible straight line that satisfies the wrong
# derivative at the boundary. Nothing fails; the answer is just a solution to a different
# problem.
#
# ### 7c. Galerkin on advection: oscillations, and the same cure as notebook 13
#
# Apply plain Galerkin to steady advection-diffusion,
# $-\varepsilon u'' + a u' = 0$ with $u(0)=0$, $u(1)=1$. With linear elements the advective
# term produces a **central** difference — and central differencing on advection is
# unstable in exactly the dispersive way `13` §7b showed. The control parameter is the cell
# Péclet number $Pe = ah/2\varepsilon$.

# %%
def advection_diffusion_fem(n_elem, eps, a=1.0, supg=False):
    """Galerkin (or SUPG-stabilised) linear elements for -eps u'' + a u' = 0."""
    nodes_a = np.linspace(0.0, 1.0, n_elem + 1)
    h = nodes_a[1] - nodes_a[0]
    pe = a * h / (2 * eps)
    tau = (h / (2 * a)) * (1.0 / np.tanh(pe) - 1.0 / pe) if supg and pe > 0 else 0.0

    pts, wts = GAUSS[3]
    n_shape, dn_shape = shape_functions(1, pts)
    k_mat = np.zeros((n_elem + 1, n_elem + 1))
    jac = 0.5 * h
    for e in range(n_elem):
        for i in range(2):
            for j in range(2):
                diff = eps * np.sum(wts * dn_shape[i] * dn_shape[j]) / jac
                adv = a * np.sum(wts * n_shape[i] * dn_shape[j])
                stab = tau * a * a * np.sum(wts * dn_shape[i] * dn_shape[j]) / jac
                k_mat[e + i, e + j] += diff + adv + stab
    rhs = -k_mat[:, -1] * 1.0
    free = np.arange(1, n_elem)
    u = np.zeros(n_elem + 1)
    u[-1] = 1.0
    u[free] = np.linalg.solve(k_mat[np.ix_(free, free)], rhs[free])
    return nodes_a, u, pe


eps_val = 0.01
exact_ad = lambda x: (np.exp(x / eps_val) - 1) / (np.exp(1 / eps_val) - 1)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for n_el, colour in ((10, "C3"), (20, "C1"), (80, "C0")):
    xa, ua, pe = advection_diffusion_fem(n_el, eps_val)
    axes[0].plot(xa, ua, "o-", ms=3, color=colour, lw=1.1, label=f"{n_el} elements, $Pe$ = {pe:.1f}")
axes[0].plot(x_fine, exact_ad(x_fine), "k", lw=2, alpha=0.4, label="exact")
axes[0].set(xlabel="$x$", ylabel="$u$", ylim=(-0.6, 1.4), title="Plain Galerkin")
axes[0].legend(fontsize=7)

for n_el, colour in ((10, "C3"), (20, "C1"), (80, "C0")):
    xa, ua, pe = advection_diffusion_fem(n_el, eps_val, supg=True)
    axes[1].plot(xa, ua, "o-", ms=3, color=colour, lw=1.1, label=f"{n_el} elements")
axes[1].plot(x_fine, exact_ad(x_fine), "k", lw=2, alpha=0.4, label="exact")
axes[1].set(xlabel="$x$", ylabel="$u$", ylim=(-0.6, 1.4), title="SUPG-stabilised")
axes[1].legend(fontsize=7)
plt.tight_layout()
plt.show()

print(f"{'elements':>10}{'Pe':>8}{'Galerkin min':>16}{'SUPG min':>12}")
for n_el in (5, 10, 20, 40, 80):
    _, u_g, pe = advection_diffusion_fem(n_el, eps_val)
    _, u_s, _ = advection_diffusion_fem(n_el, eps_val, supg=True)
    print(f"{n_el:>10}{pe:>8.1f}{u_g.min():>16.4f}{u_s.min():>12.4f}")

# %% [markdown]
# Plain Galerkin oscillates wildly while $Pe > 1$ and becomes fine once the mesh resolves
# the boundary layer. SUPG — streamline-upwind Petrov-Galerkin — adds a term that is
# precisely an upwind bias, and it is monotone at every resolution.
#
# The structural point: **Galerkin's optimality guarantee only holds for symmetric problems.**
# Advection is not symmetric, the guarantee evaporates, and the cure is the same upwinding
# that notebook `13` reached by a completely different argument. Petrov-Galerkin — test
# functions different from basis functions — is the finite element name for it.

# %% [markdown]
# ## 8. Cost and comparison
#
# | | Finite differences (`12`) | Finite volumes (`13`) | **Finite elements** |
# |---|---|---|---|
# | Satisfies the equation | pointwise at nodes | exactly, per cell, in integral form | in a weighted average sense |
# | Unknowns are | point values | cell averages | basis-function coefficients |
# | Mesh | structured | any | **any, including curved** |
# | Order | fixed by the stencil | hard beyond 2 on unstructured meshes | **just raise the element degree** |
# | Conservative | if written in flux form | **by construction** | only in special formulations |
# | Shocks | wrong speed | **correct** | needs stabilisation |
# | Error theory | Taylor-based | mostly empirical | **complete and rigorous** |
# | Cost per unknown | lowest | low | highest (assembly + solve) |
#
# **Where finite elements win.** Complex geometry, where generating a structured grid is
# impossible and a finite volume scheme would struggle to exceed second order. Elliptic and
# parabolic problems, where the symmetric structure makes Galerkin optimal. And anywhere
# you want a guaranteed, computable error estimate — the *a posteriori* theory supports
# adaptive mesh refinement that genuinely knows where it needs to refine.
#
# **Where they lose.** Hyperbolic conservation laws with shocks. The natural formulation is
# not conservative and smooth basis functions ring at discontinuities, so you need
# discontinuous Galerkin methods — which, revealingly, are finite elements that have adopted
# the flux machinery of finite volumes. The two families converge.
#
# For the laser-plasma hydrodynamics of `16`–`21`, finite volumes win, and that is what
# Kuchařík's codes use. For the electromagnetics of `15` at a complicated boundary, finite
# elements win.

# %% [markdown]
# ## 9. Exercises
#
# 1. The nodal values in §5 were far more accurate than the $L^2$ error. Verify
#    superconvergence properly: measure the nodal error order and the $L^2$ error order for
#    linear elements and show they differ. Does it survive on a non-uniform mesh?
# 2. Implement cubic Hermite elements, which take both $u$ and $u'$ as unknowns at each
#    node. Confirm $\mathcal{O}(h^4)$ and explain why such elements are essential for beam
#    bending (a fourth-order equation) but overkill for Poisson.
# 3. Extend the assembly to 2D on triangles. The element stiffness matrix for a linear
#    triangle has a closed form in terms of the vertex coordinates — derive it, and solve
#    Poisson on an L-shaped domain. What happens to the convergence rate at the re-entrant
#    corner, and why?
# 4. Implement a posteriori error estimation: compute an element-wise residual indicator,
#    refine the worst 20% of elements, and iterate. Compare the error against uniform
#    refinement at equal cost on the L-shaped domain from exercise 3.
#
# ## 10. References
#
# - Scherer, *Computational Physics*, 3rd ed. — §12.4 (weighted residual based methods:
#   §12.4.1 point collocation, §12.4.2 sub-domain, §12.4.3 least squares, §12.4.4 Galerkin),
#   §12.6 (finite elements: §12.6.1 one-dimensional elements, §12.6.3 one-dimensional
#   Galerkin FEM), §12.7 (boundary element method).
# - Kuchařík, *Equation discretization* (`refs/PF2/discr.pdf`) — "Metoda konečných prvků",
#   the weak formulation and Galerkin methods. Czech version `discr_cz.pdf` is the source of
#   the Czech terminology (slabá formulace, testovací funkce).
# - `refs/Literatura/Computational Electromagnetics.tar` — `FEM.pdf` and *Introduction to
#   the finite element method in electromagnetics*, which is the CF1 exam framing.
# - Reference implementation: `refs/2025/Priklady/FEM/fem1d_poisson_commented_v2.py`, and
#   `femcode.m` / `femcode3.m` for the 2D triangular case of exercise 3.
# - Brooks & Hughes, *Streamline upwind/Petrov-Galerkin formulations*, Comput. Methods Appl.
#   Mech. Engrg. 32 (1982) 199 — the SUPG stabilisation of §7c.
# - Implementation: `shared/cfphys/pde/fem.py`.
