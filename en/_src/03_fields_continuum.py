# %% [markdown]
# # 03 — Fields and continuum
#
# **What this is for.** Notebooks `06`–`11` treat matter as particles. Notebooks `12`–`21`
# treat it as a continuous field, and almost every difficulty there comes from one shift in
# viewpoint: you stop following individual stuff and start watching fixed points in space —
# or you deliberately refuse to, and follow the stuff instead. That choice is the difference
# between Eulerian and Lagrangian methods, and it is the organising idea of the whole
# hydrodynamics part.
#
# This notebook builds up to it: fields, Poisson's equation, the Lorentz force, then the
# material derivative, conservation laws, equations of state, and why shocks are inevitable.
#
# **Read before:** `01_math_toolkit` §4–§6 (gradient/divergence/Laplacian, Gauss's theorem,
# PDE classification).
# **Feeds into:** `11` (PIC), `12`–`15` (PDE discretisation and FDTD), `16`–`21` (all of
# hydrodynamics). §4 is the one to come back to when ALE stops making sense.

# %%
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt

from cfphys.util import use_style

use_style()
rng = np.random.default_rng(0)

# %% [markdown]
# ## 1. Fields
#
# **In words.** A field is a number — or a vector — attached to every point in space. The
# temperature in a room is a scalar field; the wind in it is a vector field. The move from
# "a list of particles" to "a function of position" is the single biggest conceptual jump in
# computational physics, and the reason is practical: $10^{23}$ molecules will not fit in
# memory, but a smooth function on a $100^3$ grid will.
#
# **The equations.** For electrostatics, the field of a point charge $q$ at the origin is
#
# $$\mathbf{E}(\mathbf{r}) = \frac{q}{4\pi\varepsilon_0}\frac{\mathbf{r}}{|\mathbf{r}|^3},
# \qquad \mathbf{E} = -\nabla \phi, \qquad \phi(\mathbf{r}) = \frac{q}{4\pi\varepsilon_0 |\mathbf{r}|}$$
#
# Note the structure: a scalar potential $\phi$ that is easy to store, and a vector field
# obtained from it by differentiation. That is exactly the $\mathbf{F} = -\nabla U$ pattern
# from `02` §1 — same mathematics, different name.

# %%
def point_charge_potential(X, Y, charges, softening=0.05):
    """Potential of point charges [(q, x, y), ...] in units where 1/(4 pi eps0) = 1."""
    phi = np.zeros_like(X)
    for q, cx, cy in charges:
        r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2 + softening**2)
        phi += q / r
    return phi


n = 200
x = y = np.linspace(-2, 2, n)
dx = x[1] - x[0]
X, Y = np.meshgrid(x, y, indexing="ij")

dipole = [(+1.0, -0.6, 0.0), (-1.0, +0.6, 0.0)]
phi = point_charge_potential(X, Y, dipole)
dphi_dx, dphi_dy = np.gradient(phi, dx, dx)
Ex, Ey = -dphi_dx, -dphi_dy          # E = -grad phi

fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
im = axes[0].contourf(X, Y, np.clip(phi, -3, 3), levels=25, cmap="RdBu_r")
axes[0].set(title="potential $\\phi$ (a scalar field)", xlabel="$x$", ylabel="$y$")
axes[0].grid(False)
fig.colorbar(im, ax=axes[0], fraction=0.046)

axes[1].streamplot(x, y, Ex.T, Ey.T, density=1.1, linewidth=0.7,
                   color=np.hypot(Ex, Ey).T, cmap="viridis")
axes[1].plot([-0.6, 0.6], [0, 0], "o", color="k", ms=6)
axes[1].set(title="field $\\mathbf{E} = -\\nabla\\phi$ (a vector field)", xlabel="$x$",
            xlim=(-2, 2), ylim=(-2, 2))
axes[1].grid(False)
plt.tight_layout()
plt.show()

# %% [markdown]
# Field lines run from positive to negative charge and are densest where the field is
# strongest. Nothing here required tracking charges individually once $\phi$ was built —
# which is the point. That is also the trick behind Particle-in-Cell (`11`): deposit
# particles onto a mesh, solve for the field once, then push every particle with it.

# %% [markdown]
# ## 2. Poisson's equation
#
# **In words.** Given where the charge is, where is the potential? Not a local question —
# charge here changes the potential everywhere. That non-locality is what makes elliptic
# equations expensive, and what makes them a *solve* rather than a *march*.
#
# **The equation.**
#
# $$\nabla^2 \phi = -\frac{\rho}{\varepsilon_0}$$
#
# It is the elliptic case from `01_math_toolkit` §6: no time, information everywhere at
# once, and a boundary condition required on every part of the boundary.
#
# **The code.** Discretise the Laplacian with the compact 5-point stencil, which turns the
# PDE into a sparse linear system $A\phi = b$, and solve it directly.

# %%
def poisson_2d(rho, h, ):
    """Solve laplacian(phi) = -rho on a square grid with phi = 0 on the boundary.

    The 5-point stencil (1, 1, -4, 1, 1)/h^2 becomes a sparse matrix; one direct solve
    replaces any iteration. See notebook 12 for finite differences in general.
    """
    m = rho.shape[0] - 2                                 # interior points per side
    main = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(m, m)) / h**2
    eye = sp.identity(m)
    A = sp.kron(eye, main) + sp.kron(main, eye)          # 2D Laplacian = sum of 1D ones
    b = -rho[1:-1, 1:-1].ravel()
    phi = np.zeros_like(rho)
    phi[1:-1, 1:-1] = spla.spsolve(A.tocsr(), b).reshape(m, m)
    return phi


n = 128
h = 2.0 / (n - 1)
xg = np.linspace(-1, 1, n)
Xg, Yg = np.meshgrid(xg, xg, indexing="ij")

rho = np.zeros((n, n))
rho[(Xg + 0.35) ** 2 + Yg**2 < 0.15**2] = +1.0          # a positive blob
rho[(Xg - 0.35) ** 2 + Yg**2 < 0.15**2] = -1.0          # a negative blob

phi_num = poisson_2d(rho, h)
residual = (np.roll(phi_num, 1, 0) + np.roll(phi_num, -1, 0)
            + np.roll(phi_num, 1, 1) + np.roll(phi_num, -1, 1) - 4 * phi_num) / h**2 + rho

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, field, title in zip(axes, [rho, phi_num, np.abs(residual)[2:-2, 2:-2]],
                            ["source $\\rho$", "solution $\\phi$", "$|\\nabla^2\\phi + \\rho|$"]):
    im = ax.imshow(field.T, origin="lower", cmap="RdBu_r" if title[0] != "$" or "|" not in title else "viridis")
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()
plt.show()

print(f"grid {n}x{n}  ->  {(n - 2) ** 2} unknowns")
print(f"max residual in the interior: {np.abs(residual)[2:-2, 2:-2].max():.2e}")

# %% [markdown]
# The residual is at round-off: the direct solve satisfies the discrete equation exactly.
# Any remaining error is the *discretisation* error — the gap between the 5-point stencil
# and the true Laplacian — not a solver error. Keeping those two straight is essential when
# a simulation disagrees with reality.
#
# A warning on cost: this matrix has $(n-2)^2$ unknowns, so direct solution scales badly.
# At $n = 1000$ it is already impractical, which is why real codes use multigrid or
# conjugate gradients (Scherer §5.6).

# %% [markdown]
# ## 3. The Lorentz force
#
# **In words.** Electric fields push charges along the field. Magnetic fields push them
# *sideways* — perpendicular to both the field and the motion — so they do no work and
# cannot change a particle's speed, only its direction. Together they produce the spiral
# and drift motions that all of plasma physics is made of.
#
# **The equation.**
#
# $$\mathbf{F} = q\left(\mathbf{E} + \mathbf{v} \times \mathbf{B}\right)$$
#
# **The code.** A charge in a uniform $\mathbf{B}$ along $z$ and a uniform $\mathbf{E}$
# along $x$. Push it with the same velocity Verlet idea from `06`.

# %%
GYRO_PERIOD = 2 * np.pi            # 2 pi m / (q B) with q = m = |B| = 1
STEPS_PER_ORBIT = 300


def push_lorentz(v0, E, B, q=1.0, m=1.0, dt=GYRO_PERIOD / STEPS_PER_ORBIT,
                 steps=10 * STEPS_PER_ORBIT):
    """Boris-style half-step push of one charged particle. Returns the trajectory."""
    pos = np.zeros(3)
    vel = np.array(v0, dtype=float)
    track = np.empty((steps, 3))
    for i in range(steps):
        track[i] = pos
        acc = q / m * (E + np.cross(vel, B))
        v_half = vel + 0.5 * dt * acc
        pos = pos + dt * v_half
        acc = q / m * (E + np.cross(v_half, B))
        vel = v_half + 0.5 * dt * acc
    return track


B = np.array([0.0, 0.0, 1.0])
fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))

track = push_lorentz([1.0, 0.0, 0.0], np.zeros(3), B)
axes[0].plot(track[:, 0], track[:, 1], lw=1)
axes[0].set(title="$\\mathbf{E} = 0$: a closed circle (gyration)", xlabel="$x$", ylabel="$y$")
axes[0].set_aspect("equal")

track = push_lorentz([1.0, 0.0, 0.0], np.array([0.2, 0.0, 0.0]), B)
axes[1].plot(track[:, 0], track[:, 1], lw=1)
axes[1].set(title="$\\mathbf{E} \\perp \\mathbf{B}$: gyration plus a sideways drift",
            xlabel="$x$", ylabel="$y$")
axes[1].set_aspect("equal")
plt.tight_layout()
plt.show()

E_vec = np.array([0.2, 0.0, 0.0])
elapsed = (len(track) - 1) * GYRO_PERIOD / STEPS_PER_ORBIT      # exactly 10 orbits
drift_measured = (track[-1] - track[0]) / elapsed
drift_theory = np.cross(E_vec, B) / np.dot(B, B)

print(f"trajectory spans {elapsed / GYRO_PERIOD:.2f} gyro-orbits, so gyration averages out")
print(f"measured drift : [{', '.join(f'{v:+.4f}' for v in drift_measured)}]")
print(f"theory (ExB)/B^2: [{', '.join(f'{v:+.4f}' for v in drift_theory)}]")

# %% [markdown]
# The drift is perpendicular to **both** $\mathbf{E}$ and $\mathbf{B}$ — with
# $\mathbf{E}$ along $x$ and $\mathbf{B}$ along $z$ it points along $-y$ — and its velocity
# is $(\mathbf{E} \times \mathbf{B}) / |\mathbf{B}|^2$, independent of charge, mass and
# speed. Every particle drifts together, which is why this motion carries no current and
# is so important in magnetised plasmas. Notebook `11` pushes millions of particles this
# way with fields that the particles themselves generate.
#
# The measured drift lands about 3% below theory. That gap is the integrator, not the
# physics: this push treats the magnetic force like any other force, and a magnetic force
# should produce a pure *rotation*, which no ordinary Taylor-series scheme reproduces
# exactly. The standard fix is the **Boris pusher**, which splits the step into an electric
# half-kick, an exact rotation, and a second half-kick — making the gyro-radius exact for
# any timestep. Notebook `11` uses it, because PIC codes run for millions of steps and a 3%
# error per orbit is not survivable.

# %% [markdown]
# ## 4. The material derivative — the idea that makes Lagrangian click
#
# **This is the most important section in this notebook.** Read it twice if necessary.
#
# **In words.** There are two ways to measure the temperature of a river.
#
# - Stand on the bank with a thermometer in the water at one fixed spot. You measure
#   $\partial T/\partial t$ — how the temperature *at that place* changes. This is the
#   **Eulerian** view: a fixed grid, stuff flowing through it.
# - Get in a boat, drift with the current, and hold the thermometer over the side. You
#   measure $\mathrm{D}T/\mathrm{D}t$ — how the temperature *of the water you are travelling
#   with* changes. This is the **Lagrangian** view: the grid moves with the material.
#
# These give different numbers, and both are correct. If the river is warm downstream and
# cold upstream but unchanging in time, the person on the bank measures exactly zero, while
# the person in the boat watches the thermometer climb steadily.
#
# **The equation.** The difference between them is entirely due to motion:
#
# $$\frac{\mathrm{D}}{\mathrm{D}t} = \underbrace{\frac{\partial}{\partial t}}_{\text{local change}} + \underbrace{(\mathbf{u}\cdot\nabla)}_{\text{advection}}$$
#
# The extra term is why Eulerian codes need upwinding and flux limiters (`13`) and why
# Lagrangian codes do not — they have no advection term at all, because they move with
# $\mathbf{u}$. That advantage is what makes staggered Lagrangian hydrodynamics (`18`)
# attractive, and the price is that the mesh tangles, which is what ALE (`19`) exists to fix.
#
# **The code.** A temperature field that is completely steady in time, with the fluid
# flowing through it at constant speed.

# %%
L, n = 2 * np.pi, 400
xs = np.linspace(0, L, n, endpoint=False)
u = 0.8                                               # uniform flow speed

T_field = lambda x: np.sin(x) + 0.3 * np.sin(3 * x)   # steady: no t dependence at all
dT_dx = lambda x: np.cos(x) + 0.9 * np.cos(3 * x)

times = np.linspace(0, 6, 300)
probe_x = 1.0                                         # the person on the bank
parcel_x = (probe_x + u * times) % L                  # the person in the boat

eulerian = np.full_like(times, 0.0)                   # dT/dt at a fixed point: identically 0
lagrangian = u * dT_dx(parcel_x)                      # DT/Dt = u dT/dx

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(xs, T_field(xs), label="$T(x)$, unchanging in time")
axes[0].plot(probe_x, T_field(probe_x), "o", color="crimson", ms=8, label="fixed probe")
axes[0].plot(parcel_x[::25], T_field(parcel_x[::25]), ".", color="C2", label="drifting parcel")
axes[0].set(xlabel="$x$", ylabel="$T$", title="One steady field, two observers")
axes[0].legend(fontsize=8)

axes[1].plot(times, eulerian, lw=2, label=r"Eulerian  $\partial T/\partial t = 0$")
axes[1].plot(times, lagrangian, lw=2, label=r"Lagrangian  $\mathrm{D}T/\mathrm{D}t = u\,\partial T/\partial x$")
axes[1].axhline(0, color="k", lw=0.5)
axes[1].set(xlabel="time", ylabel="rate of change of $T$", title="Same physics, different answer")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"fixed probe sees           : {eulerian.std():.1e}  (exactly zero, nothing changes there)")
print(f"drifting parcel sees, |max|: {np.abs(lagrangian).max():.3f}")

# %% [markdown]
# The Eulerian observer reports "nothing is happening". The Lagrangian observer reports
# strong heating and cooling. Neither is wrong; they are answering different questions.
#
# **The practical consequence.** If you write your equations in the Eulerian frame you must
# discretise the $(\mathbf{u}\cdot\nabla)$ term, and that term is the source of essentially
# every numerical headache in `13` and `16` — numerical diffusion, oscillations, limiters,
# CFL conditions. If you write them in the Lagrangian frame the term vanishes, and instead
# your mesh deforms until it is useless. ALE (`19`) is the engineering compromise: move the
# mesh with the fluid, but when it gets too distorted, nudge it back and interpolate.

# %% [markdown]
# ## 5. Continuum variables and conservation laws
#
# **In words.** Hydrodynamics replaces particles with three fields: density $\rho$ (how much
# mass per volume), velocity $\mathbf{u}$ (where it is going), and pressure $p$ (how hard it
# pushes). Every equation in Part 4 is a bookkeeping statement about one of these: *the only
# way the amount of X inside a region changes is if X flows across the boundary*.
#
# **The equations.** In integral form, for a fixed volume $V$:
#
# $$\frac{\mathrm{d}}{\mathrm{d}t}\int_V \rho\, \mathrm{d}V = -\oint_{\partial V} \rho\mathbf{u}\cdot\mathbf{n}\, \mathrm{d}S$$
#
# Apply Gauss's theorem (`01_math_toolkit` §5) and shrink the volume, and you get the
# differential form:
#
# $$\frac{\partial \rho}{\partial t} + \nabla\cdot(\rho\mathbf{u}) = 0$$
#
# **Which form matters.** The integral form is the honest one: it is exactly true for any
# region of any size. The differential form requires the fields to be differentiable, and at
# a shock they are not. This is why finite volume methods (`13`) discretise the integral form
# and get shocks right, while naive finite differences on the differential form do not.
#
# **The code.** Advect a density bump and check that total mass is conserved to round-off.

# %%
def advect_conservative(rho, u, dt, dx, steps):
    """Upwind finite volume: update each cell by the fluxes across its two faces."""
    for _ in range(steps):
        flux = u * rho                                     # upwind for u > 0
        rho = rho - dt / dx * (flux - np.roll(flux, 1))
    return rho


n = 300
xs = np.linspace(0, 1, n, endpoint=False)
dx = xs[1] - xs[0]
rho0 = 1.0 + np.exp(-200 * (xs - 0.3) ** 2)
rho_t = advect_conservative(rho0.copy(), 1.0, 0.5 * dx, dx, 400)

fig, ax = plt.subplots()
ax.plot(xs, rho0, "k--", lw=1, label="initial")
ax.plot(xs, rho_t, label="after advection")
ax.set(xlabel="$x$", ylabel=r"$\rho$", title="Mass moves, but none is created or destroyed")
ax.legend()
plt.show()

print(f"total mass, initial : {rho0.sum() * dx:.12f}")
print(f"total mass, final   : {rho_t.sum() * dx:.12f}")
print(f"relative change     : {abs(rho_t.sum() - rho0.sum()) / rho0.sum():.2e}")

# %% [markdown]
# Mass is conserved to twelve digits — and not because the scheme is accurate. It is not;
# the bump has visibly smeared. Conservation holds because of the *form* of the update:
# whatever leaves cell $i$ through its right face is exactly what enters cell $i+1$ through
# its left face, so the sum telescopes. That is the finite volume guarantee, and it is
# structural, not numerical. Notebook `13` builds on it properly.

# %% [markdown]
# ## 6. Equation of state and the speed of sound
#
# **In words.** Mass, momentum and energy conservation give three equations but four
# unknowns ($\rho$, $\mathbf{u}$, $E$, $p$). The missing relation is a statement about the
# material itself: squeeze it this hard, and it pushes back that hard. That is the
# **equation of state**, and it is where the physics of the substance enters what is
# otherwise pure bookkeeping.
#
# **The equations.** For an ideal gas,
#
# $$p = (\gamma - 1)\rho\varepsilon$$
#
# with $\varepsilon$ the specific internal energy and $\gamma$ the ratio of specific heats
# ($5/3$ for a monatomic gas, $7/5$ for a diatomic one). The sound speed follows:
#
# $$c = \sqrt{\left(\frac{\partial p}{\partial \rho}\right)_{\!s}} = \sqrt{\frac{\gamma p}{\rho}}$$
#
# **Why $c$ matters numerically.** It is the fastest speed at which information travels in
# the fluid, so it sets the CFL limit (`01_math_toolkit` §7) for every explicit hydrodynamics
# scheme: $\Delta t \le \Delta x / (|u| + c)$. A hot, fast-moving region anywhere in the
# domain throttles the timestep everywhere.

# %%
gamma = 5 / 3
rho_s = np.linspace(0.2, 3.0, 300)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for eps in (0.5, 1.0, 2.0):
    axes[0].plot(rho_s, (gamma - 1) * rho_s * eps, label=f"$\\varepsilon$ = {eps}")
axes[0].set(xlabel=r"$\rho$", ylabel="$p$", title="Ideal gas EOS: $p = (\\gamma-1)\\rho\\varepsilon$")
axes[0].legend(fontsize=8)

for eps in (0.5, 1.0, 2.0):
    p_s = (gamma - 1) * rho_s * eps
    axes[1].plot(rho_s, np.sqrt(gamma * p_s / rho_s), label=f"$\\varepsilon$ = {eps}")
axes[1].set(xlabel=r"$\rho$", ylabel="$c$", title="Sound speed depends on energy, not density")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

for eps in (0.5, 1.0, 2.0):
    c = np.sqrt(gamma * (gamma - 1) * eps)
    print(f"eps = {eps:.1f}  ->  c = {c:.4f},  dt limit at dx = 0.01, u = 1: "
          f"{0.01 / (1 + c):.5f}")

# %% [markdown]
# For an ideal gas the sound speed is independent of density — it depends only on the
# internal energy. Real materials are not so kind: notebook `21` covers tabulated equations
# of state, where $p$ and $c$ come from interpolating measured data, and where phase
# transitions make $c$ do unpleasant things.

# %% [markdown]
# ## 7. Why shocks are inevitable
#
# **In words.** In a gas, the speed at which a disturbance travels depends on the state of
# the gas. Hot, compressed regions carry signals faster than cold, rarefied ones. So the
# back of a compression wave catches up with its front. The profile steepens, and steepens,
# and in finite time the solution would have to be multi-valued — which is impossible, so
# nature inserts a discontinuity instead. That is a shock.
#
# **The equation.** The simplest model is the inviscid Burgers equation, where the wave speed
# *is* the solution:
#
# $$\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} = 0$$
#
# Tall parts of $u$ move right faster than short parts. There is no way for this not to
# break.
#
# **The code.** Start with a smooth sine wave and watch it turn into a sawtooth.

# %%
def burgers_step(u, dt, dx):
    """Conservative upwind step for u_t + (u^2/2)_x = 0."""
    f = 0.5 * u**2
    f_face = np.where(u > 0, f, np.roll(f, -1))        # upwind by the local sign
    return u - dt / dx * (f_face - np.roll(f_face, 1))


n = 800
xs = np.linspace(0, 2 * np.pi, n, endpoint=False)
dx = xs[1] - xs[0]
u = np.sin(xs).copy()
dt = 0.2 * dx

fig, ax = plt.subplots()
t_now, wanted = 0.0, iter([0.0, 0.4, 0.8, 1.0, 1.6])
want = next(wanted)
while True:
    if t_now >= want - 1e-9:
        ax.plot(xs, u, lw=1.3, label=f"$t$ = {want:.1f}")
        try:
            want = next(wanted)
        except StopIteration:
            break
    u = burgers_step(u, dt, dx)
    t_now += dt

ax.axvline(np.pi, color="grey", ls=":", lw=1)
ax.set(xlabel="$x$", ylabel="$u$", title="Burgers: a smooth wave steepens into a shock")
ax.legend(fontsize=8)
plt.show()

print("the characteristics first cross at t = 1 / max|du/dx| = 1.0")
print("after that, no smooth solution exists — only a weak (discontinuous) one")

# %% [markdown]
# The wave steepens until, at $t = 1$, the slope at $x = \pi$ becomes vertical. Beyond that
# there is no classical solution at all: the PDE in differential form has no answer, and
# only the **integral** form of the conservation law still makes sense. That is the precise
# moment the differential-form reasoning of §5 fails and the finite volume framework becomes
# mandatory rather than merely convenient.
#
# Three consequences that drive all of Part 4:
#
# 1. Schemes must be **conservative** (built on fluxes), or they converge to a shock moving
#    at the wrong speed — a wrong answer that still looks plausible.
# 2. High-order schemes **oscillate** near discontinuities. Flux limiters (`13`) exist to
#    suppress that without destroying accuracy in smooth regions.
# 3. Lagrangian schemes (`18`) compress their mesh into the shock, which is both the best
#    possible resolution and a recipe for mesh tangling.

# %% [markdown]
# ## 8. Exercises
#
# 1. The Poisson solve in §2 used a direct sparse factorisation. Time it for
#    $n = 32, 64, 128, 256$ and measure the scaling exponent. Compare against the
#    $\mathcal{O}(n^2)$ count of unknowns — why is the exponent larger?
# 2. In §3, give the particle an initial velocity along $\mathbf{B}$ as well. What does the
#    trajectory become? Verify that the component of speed along $\mathbf{B}$ is exactly
#    constant, and explain why from $\mathbf{F} = q\mathbf{v}\times\mathbf{B}$.
# 3. §4 used a uniform flow. Make $u$ depend on $x$ and show the material derivative picks up
#    a second effect: a parcel is now also stretched or compressed. Which term in
#    $\partial_t \rho + \nabla\cdot(\rho\mathbf{u}) = 0$ does that correspond to?
# 4. Run the Burgers solver past $t = 1$ and measure the shock's position over time. Compare
#    with the Rankine-Hugoniot speed $s = (u_L + u_R)/2$. Then break it deliberately: solve
#    the *non*-conservative form $u_t + u u_x = 0$ with the same upwinding and show the shock
#    moves at the wrong speed.
#
# ## 9. References
#
# - Kuchařík, *Fluid Simulations of Laser-Produced Plasmas* (`refs/PF2/main.pdf`) — pp. 3–8
#   introduce the continuum variables, the Euler equations and the EOS closure exactly as
#   used here; the Lagrangian/Eulerian distinction of §4 is its central theme.
# - Kuchařík, *Computational Fluid Dynamics* (`refs/PF2/cfd.pdf`) — motivation and the
#   Eulerian framework.
# - Scherer, *Computational Physics*, 3rd ed. — ch. 18 (electrostatics and the Poisson
#   equation, including §18.1.2 on numerical methods), ch. 19 (the advection equation).
# - Klimo, *Počítačová fyzika 1*, lectures 7–8 (`refs/2025/lekce7.pptx`, `lekce8.pptx`) —
#   Maxwell's equations and the fields of §1 and §3.
