# %% [markdown]
# # 01 — Math toolkit
#
# **What this is for.** Almost every method in this collection is built from four ideas:
# Taylor expansion, finite differences, the divergence theorem, and a stability condition.
# This notebook introduces each one in plain language, then as an equation, then as code you
# can run. Nothing here is physics yet — it is the vocabulary the physics notebooks assume.
#
# Primer notebooks (`01`–`03`) have a different shape from the method notebooks: instead of
# one algorithm examined from ten angles, they walk through several concepts, each with the
# same three beats — *what it means*, *the equation*, *the code*.
#
# **Read before:** nothing.
# **Feeds into:** every notebook from `04` onward. The PDE notebooks (`12`–`15`) lean on
# §2–§4 and §6 especially hard.

# %%
import numpy as np
import matplotlib.pyplot as plt

from cfphys.util import observed_order, refine, use_style

use_style()
rng = np.random.default_rng(0)

# %% [markdown]
# ## 1. Taylor expansion — the one idea underneath everything
#
# **In words.** If you know a function's value and its slopes at one point, you can predict
# its value a short distance away. The further you go, the more slopes you need. Every
# numerical scheme in this repo is secretly a Taylor expansion that someone truncated.
#
# **The equation.**
#
# $$f(x+h) = f(x) + h f'(x) + \frac{h^2}{2!} f''(x) + \frac{h^3}{3!} f'''(x) + \dots$$
#
# The term you throw away is the error you accept. Cut after $h f'$ and your error is
# proportional to $h^2$; cut after the $h^2$ term and it is proportional to $h^3$.

# %%
def taylor(f_derivs, x, h, order):
    """Taylor estimate of f(x+h) from derivative values [f, f', f'', ...] at x."""
    from math import factorial
    return sum(f_derivs[k] * h**k / factorial(k) for k in range(order + 1))


x0, h = 1.0, 0.5
# derivatives of sin at x0: sin, cos, -sin, -cos, sin, ...
derivs = [np.sin(x0), np.cos(x0), -np.sin(x0), -np.cos(x0), np.sin(x0)]
exact = np.sin(x0 + h)

print(f"exact sin({x0 + h}) = {exact:.10f}\n")
for order in range(5):
    est = taylor(derivs, x0, h, order)
    print(f"  truncated after h^{order}:  {est:.10f}   error {abs(est - exact):.2e}")

# %% [markdown]
# Each extra term buys roughly one more correct digit *for this particular $h$*. The real
# payoff is how fast the error shrinks when $h$ shrinks — that is what "order" means, and
# it is the subject of the next section.

# %% [markdown]
# ## 2. Finite differences and order of accuracy
#
# **In words.** A derivative is a limit of a ratio. A computer cannot take limits, so it
# stops at some small but finite $h$. Which nearby points you use decides how much error
# that leaves behind.
#
# **The equations.** Rearranging the Taylor series above gives
#
# $$f'(x) \approx \frac{f(x+h) - f(x)}{h} \quad\text{(forward, error } \mathcal{O}(h)\text{)}$$
# $$f'(x) \approx \frac{f(x+h) - f(x-h)}{2h} \quad\text{(central, error } \mathcal{O}(h^2)\text{)}$$
# $$f''(x) \approx \frac{f(x+h) - 2f(x) + f(x-h)}{h^2} \quad\text{(error } \mathcal{O}(h^2)\text{)}$$
#
# The central formula is better for free: the $h^2 f''$ terms from $f(x+h)$ and $f(x-h)$
# have opposite signs and cancel. That cancellation is the whole trick.

# %%
def forward_diff(f, x, h):
    return (f(x + h) - f(x)) / h


def central_diff(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


def second_diff(f, x, h):
    return (f(x + h) - 2 * f(x) + f(x - h)) / h**2


x0 = 1.0
hs = refine(0.1, 8)                      # 0.1, 0.05, 0.025, ...
err_fwd = np.abs(forward_diff(np.sin, x0, hs) - np.cos(x0))
err_cen = np.abs(central_diff(np.sin, x0, hs) - np.cos(x0))
err_2nd = np.abs(second_diff(np.sin, x0, hs) + np.sin(x0))

print(f"measured order, forward : {observed_order(hs, err_fwd):.3f}   (expect 1)")
print(f"measured order, central : {observed_order(hs, err_cen):.3f}   (expect 2)")
print(f"measured order, second  : {observed_order(hs, err_2nd):.3f}   (expect 2)")

fig, ax = plt.subplots()
ax.loglog(hs, err_fwd, "o-", label="forward, $\\mathcal{O}(h)$")
ax.loglog(hs, err_cen, "s-", label="central, $\\mathcal{O}(h^2)$")
ax.loglog(hs, err_2nd, "^-", label="second derivative, $\\mathcal{O}(h^2)$")
ax.set(xlabel="$h$", ylabel="absolute error", title="Order of accuracy is a slope on a log-log plot")
ax.legend()
plt.show()

# %% [markdown]
# **How to read this plot.** On log-log axes a power law $\text{err} \propto h^p$ is a
# straight line of slope $p$. Reading that slope off a refinement study is the standard way
# to check that an implementation actually achieves the order its derivation promised — if
# you derived a second-order scheme and measure 1.0, you have a bug. Every method notebook
# in this collection repeats this measurement in its section 6.

# %% [markdown]
# ## 3. Where it breaks: truncation versus round-off
#
# **In words.** "Smaller $h$ is more accurate" is only half true. Truncation error does
# shrink with $h$ — but $f(x+h) - f(x)$ subtracts two nearly equal numbers, and a double
# holds only ~16 digits. Push $h$ too small and you are subtracting noise from noise.
#
# **The equation.** Total error behaves roughly like
#
# $$E(h) \approx \underbrace{C h^p}_{\text{truncation}} + \underbrace{\frac{\varepsilon}{h}}_{\text{round-off}}, \qquad \varepsilon \approx 2.2 \times 10^{-16}$$
#
# which has a minimum, not a limit. There is a best $h$, and going below it makes things worse.

# %%
hs = np.logspace(-1, -14, 60)
err = np.abs(central_diff(np.sin, 1.0, hs) - np.cos(1.0))
best = hs[np.argmin(err)]

fig, ax = plt.subplots()
ax.loglog(hs, err, ".-")
ax.axvline(best, color="crimson", ls="--", label=f"best $h \\approx$ {best:.1e}")
ax.set(xlabel="$h$", ylabel="absolute error",
       title="Truncation error falls, round-off rises — the error has a floor")
ax.invert_xaxis()
ax.legend()
plt.show()

print(f"machine epsilon      : {np.finfo(float).eps:.3e}")
print(f"best achievable error: {err.min():.3e} at h = {best:.3e}")

# %% [markdown]
# This is why nobody computes derivatives by differencing when they can avoid it, and why
# the refinement studies later in this collection stop long before $h \to 0$: past the
# minimum the measured order goes meaningless.

# %% [markdown]
# ## 4. Gradient, divergence, Laplacian
#
# **In words.**
#
# - **Gradient** $\nabla f$ — a scalar in, a vector out. Points uphill, length is the steepness.
# - **Divergence** $\nabla \cdot \mathbf{F}$ — a vector in, a scalar out. How much the field
#   spreads out of a point: positive is a source, negative is a sink.
# - **Laplacian** $\nabla^2 f = \nabla \cdot \nabla f$ — how much a point differs from the
#   average of its neighbours. Zero means perfectly smooth.
#
# **The equations.** In 3D Cartesian coordinates,
#
# $$\nabla f = \left(\partial_x f,\ \partial_y f,\ \partial_z f\right), \qquad
# \nabla \cdot \mathbf{F} = \partial_x F_x + \partial_y F_y + \partial_z F_z, \qquad
# \nabla^2 f = \partial_{xx} f + \partial_{yy} f + \partial_{zz} f$$
#
# Discretely, each $\partial$ becomes one of the differences from §2.

# %%
def grad(f, spacing):
    """Gradient of a scalar field on a uniform grid, central differences inside."""
    return np.stack(np.gradient(f, *spacing), axis=0)


def divergence(F, spacing):
    """Divergence of a vector field F with shape (dim, *grid)."""
    return sum(np.gradient(F[i], spacing[i], axis=i) for i in range(len(F)))


def laplacian(f, spacing):
    return divergence(grad(f, spacing), spacing)


n = 101
x = y = np.linspace(-2, 2, n)
dx = x[1] - x[0]
X, Y = np.meshgrid(x, y, indexing="ij")

f = np.exp(-(X**2 + Y**2))                       # a Gaussian bump
lap_numeric = laplacian(f, (dx, dx))
lap_exact = 4 * (X**2 + Y**2 - 1) * f            # analytic Laplacian of exp(-r^2)

# the compact 5-point stencil, for comparison (periodic roll is fine for an interior check)
lap_compact = (np.roll(f, -1, 0) + np.roll(f, 1, 0)
               + np.roll(f, -1, 1) + np.roll(f, 1, 1) - 4 * f) / dx**2

err = np.abs(lap_numeric - lap_exact)
print(f"np.gradient twice, whole domain : {err.max():.2e}")
print(f"np.gradient twice, interior only: {err[2:-2, 2:-2].max():.2e}")
print(f"compact 5-point,   interior only: {np.abs(lap_compact - lap_exact)[2:-2, 2:-2].max():.2e}")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
for ax, field, title in zip(axes, [f, lap_numeric, lap_numeric - lap_exact],
                            ["$f = e^{-r^2}$", "$\\nabla^2 f$ (numeric)", "numeric $-$ exact"]):
    im = ax.imshow(field.T, origin="lower", extent=[-2, 2, -2, 2], cmap="RdBu_r")
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()
plt.show()

# %% [markdown]
# The Laplacian is negative at the peak (the point is above its neighbours' average) and
# positive in the skirt. That sign convention is exactly why the diffusion equation
# $\partial_t u = \alpha \nabla^2 u$ flattens bumps — see notebook `12`.
#
# The three error numbers are worth dwelling on, because both effects recur everywhere:
#
# - **The domain edge is an order of magnitude worse than the interior.** At a boundary there
#   is no neighbour on one side, so `np.gradient` falls back to a one-sided formula. Boundary
#   treatment is where most PDE codes lose their accuracy, and where most of their bugs live.
# - **Differentiating twice is not the same as a second difference.** Applying `np.gradient`
#   twice gives the stencil $(f_{i+2} - 2f_i + f_{i-2})/(2h)^2$ — it skips the middle
#   neighbours and carries four times the truncation error of the compact
#   $(f_{i+1} - 2f_i + f_{i-1})/h^2$. Same order, four times the constant. Build the
#   Laplacian directly.

# %% [markdown]
# ## 5. Gauss's theorem, confirmed numerically
#
# **In words.** What comes out through the walls equals what is produced inside. Count the
# flux through the surface of a box, or add up the sources in its interior — same number.
# This is the single most important identity in this collection: it is the reason the finite
# volume method (notebook `13`) conserves mass exactly, and the reason the Euler equations
# (notebook `16`) are written as they are.
#
# **The equation.**
#
# $$\oint_{\partial V} \mathbf{F} \cdot \mathbf{n}\, \mathrm{d}S = \int_V \nabla \cdot \mathbf{F}\, \mathrm{d}V$$
#
# **The test.** Take $\mathbf{F} = (x^2, y^2, z^2)$ on the unit cube. Then
# $\nabla \cdot \mathbf{F} = 2(x+y+z)$ and both sides should come to exactly 3.

# %%
def flux_through_cube(F, n=200):
    """Surface integral of F.n over the unit cube, six faces by midpoint rule."""
    s = (np.arange(n) + 0.5) / n
    A, B = np.meshgrid(s, s, indexing="ij")
    cell = (1.0 / n) ** 2
    total = 0.0
    for axis in range(3):
        for side, sign in ((1.0, +1.0), (0.0, -1.0)):
            pt = [A, B]
            pt.insert(axis, np.full_like(A, side))     # the face sits at coordinate `side`
            total += sign * F(*pt)[axis].sum() * cell
    return total


def volume_integral_of_divergence(div, n=200):
    """Volume integral of div over the unit cube, midpoint rule."""
    s = (np.arange(n) + 0.5) / n
    X, Y, Z = np.meshgrid(s, s, s, indexing="ij")
    return div(X, Y, Z).sum() * (1.0 / n) ** 3


F = lambda x, y, z: np.array([x**2, y**2, z**2])
div_F = lambda x, y, z: 2 * (x + y + z)

surface = flux_through_cube(F)
volume = volume_integral_of_divergence(div_F)

print(f"surface flux   oint F.n dS = {surface:.10f}")
print(f"volume integral int div F  = {volume:.10f}")
print(f"analytic answer            = 3")
print(f"difference                 = {abs(surface - volume):.2e}")

# %% [markdown]
# Two completely different computations — one over a 2D skin, one over a 3D interior —
# agreeing to ten digits. When a finite volume scheme updates a cell using only the fluxes
# across its faces, it is this identity that guarantees whatever leaves one cell enters its
# neighbour, so the total is conserved to round-off no matter how coarse the mesh.

# %% [markdown]
# ## 6. Classifying PDEs: why the method must match the equation
#
# **In words.** Second-order PDEs come in three flavours, and they behave so differently
# that a scheme suited to one is usually wrong for another.
#
# | Type | Canonical equation | Behaviour | Information travels |
# |---|---|---|---|
# | **Hyperbolic** | $\partial_{tt}u = c^2 \partial_{xx}u$, or advection $\partial_t u + a\partial_x u = 0$ | transports, keeps sharp features, forms shocks | at finite speed, along characteristics |
# | **Parabolic** | $\partial_t u = \alpha \partial_{xx} u$ | smooths, erases detail, irreversible | instantly, everywhere |
# | **Elliptic** | $\nabla^2 u = f$ | no time at all; steady state | instantly, everywhere |
#
# **Why it matters.** Hyperbolic problems need upwinding and limiters, and have a CFL
# restriction. Parabolic problems are stiff and usually want an implicit scheme. Elliptic
# problems are a linear solve, not a time march. Notebooks `12`–`21` are largely a tour of
# the consequences.

# %%
def advect(u, a, dt, dx, steps):
    """First-order upwind advection, periodic. Hyperbolic."""
    for _ in range(steps):
        u = u - a * dt / dx * (u - np.roll(u, 1))
    return u


def diffuse(u, alpha, dt, dx, steps):
    """Explicit (FTCS) diffusion, periodic. Parabolic."""
    for _ in range(steps):
        u = u + alpha * dt / dx**2 * (np.roll(u, -1) - 2 * u + np.roll(u, 1))
    return u


n = 400
x = np.linspace(0, 1, n, endpoint=False)
dx = x[1] - x[0]
u0 = (np.abs(x - 0.3) < 0.1).astype(float)       # a square pulse: all the hard frequencies

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
axes[0].plot(x, u0, "k--", lw=1, label="initial")
axes[0].plot(x, advect(u0.copy(), 1.0, 0.4 * dx, dx, 500), label="after advection")
axes[0].set(title="Hyperbolic: the pulse moves", xlabel="$x$")
axes[0].legend()

axes[1].plot(x, u0, "k--", lw=1, label="initial")
axes[1].plot(x, diffuse(u0.copy(), 1.0, 0.4 * dx**2, dx, 500), label="after diffusion")
axes[1].set(title="Parabolic: the pulse spreads and flattens", xlabel="$x$")
axes[1].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# The advected pulse has also smeared — it should have kept its sharp edges. That smearing
# is *numerical* diffusion introduced by the first-order upwind scheme, not physics. Killing
# it without introducing spurious oscillations is the entire subject of flux limiters in
# notebook `13`.

# %% [markdown]
# ## 7. Stability: the CFL condition
#
# **In words.** An explicit scheme updates each point from its immediate neighbours. If the
# physical signal travels further than one cell in one timestep, the scheme is being asked
# to use information it has not got, and it responds by blowing up. The fix is a cap on
# $\Delta t$.
#
# **The equation.** For advection at speed $a$ on a grid of spacing $\Delta x$, the Courant
# number must satisfy
#
# $$C = \frac{|a| \Delta t}{\Delta x} \le 1$$
#
# **Note the asymmetry.** Stability is not accuracy. A stable scheme can be badly wrong; an
# unstable one is guaranteed to be useless, usually within a few hundred steps.

# %%
n = 200
x = np.linspace(0, 1, n, endpoint=False)
dx = x[1] - x[0]
u0 = np.exp(-200 * (x - 0.5) ** 2)

fig, ax = plt.subplots()
for courant, style in [(0.5, "-"), (0.9, "-"), (1.05, "--")]:
    u = advect(u0.copy(), 1.0, courant * dx, dx, 200)
    peak = np.abs(u).max()
    label = f"C = {courant}" + ("  (unstable)" if courant > 1 else "")
    ax.plot(x, np.clip(u, -2, 2), style, label=f"{label}, peak |u| = {peak:.2e}")
ax.plot(x, u0, "k:", lw=1, label="initial")
ax.set(xlabel="$x$", ylabel="$u$", ylim=(-2, 2),
       title="Cross $C = 1$ and the solution detonates")
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# At $C = 1.05$ the peak is not slightly too large — it is astronomically large, and growing
# geometrically. That is the signature of an instability: the error is multiplied by a factor
# greater than one every single step. If a simulation in this collection ever produces `nan`,
# this is the first thing to check.

# %% [markdown]
# ## 8. Exercises
#
# 1. Derive the fourth-order central difference for $f'$ using the five points
#    $x \pm 2h, x \pm h, x$. Verify with `observed_order` that you measure a slope of 4,
#    and find where round-off takes over for it — is the best $h$ larger or smaller than for
#    the second-order formula?
# 2. Section 5 used $\mathbf{F} = (x^2, y^2, z^2)$, which has a smooth divergence. Try
#    $\mathbf{F} = (\sin(5x), 0, 0)$ and halve the number of surface samples repeatedly.
#    What order of convergence does the midpoint rule give you?
# 3. The FTCS diffusion scheme has its own stability limit, $\alpha \Delta t / \Delta x^2 \le 1/2$.
#    Find it experimentally. Why is this restriction so much more painful than the advection
#    CFL when you refine the mesh?
# 4. The square pulse in §6 smeared under advection. Measure the smearing: track the pulse
#    width as a function of step count, and show it grows like $\sqrt{\text{steps}}$ —
#    the upwind scheme really is behaving like a diffusion equation.

# %% [markdown]
# ## 9. References
#
# - Scherer, *Computational Physics*, 3rd ed. — ch. 1 (error analysis, round-off vs
#   truncation), ch. 3 (numerical differentiation), ch. 12.1 (classification of differential
#   equations), ch. 12.2.2 (stability analysis).
# - Stickler & Schachinger, *Basic Concepts in Computational Physics*, 2nd ed. — the
#   numerical-error and ODE chapters.
# - Kuchařík, *Equation discretization* (`refs/PF2/discr.pdf`) — pp. 1–4 cover exactly the
#   difference stencils in §2, and are the source for the Czech terminology used in `cs/`.
# - `refs/Literatura/Úvod do počítačových simulací.pdf` — Czech-language introduction.
