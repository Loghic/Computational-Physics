# %% [markdown]
# # 03 — Pole a kontinuum
#
# **K čemu to je.** Sešity `06`–`11` berou látku jako částice. Sešity `12`–`21` ji berou jako
# spojité pole a skoro každá potíž tam pochází z jednoho posunu pohledu: přestaneš sledovat
# jednotlivou hmotu a začneš se dívat na pevné body v prostoru — nebo to schválně odmítneš a
# sleduješ hmotu. Ta volba je rozdíl mezi Eulerovskými a Lagrangeovskými metodami a je to
# organizační myšlenka celé hydrodynamické části.
#
# Tenhle sešit k ní staví cestu: pole, Poissonova rovnice, Lorentzova síla, pak materiálová
# derivace, zákony zachování, stavové rovnice a proč jsou rázové vlny nevyhnutelné.
#
# **Předpoklady:** `01_math_toolkit` §4–§6 (gradient/divergence/Laplace, Gaussova věta,
# klasifikace PDR).
# **Navazuje na to:** `11` (PIC), `12`–`15` (diskretizace PDR a FDTD), `16`–`21` (celá
# hydrodynamika). §4 je ta sekce, ke které se vracej, až přestane ALE dávat smysl.

# %%
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt

from cfphys.util import use_style

use_style()
rng = np.random.default_rng(0)

# %% [markdown]
# ## 1. Pole
#
# **Slovy.** Pole je číslo — nebo vektor — přiřazené každému bodu prostoru. Teplota v místnosti
# je skalární pole; vítr v ní vektorové. Přechod od „seznamu částic" k „funkci polohy" je ten
# největší pojmový skok v počítačové fyzice a důvod je praktický: $10^{23}$ molekul se do
# paměti nevejde, ale hladká funkce na síti $100^3$ ano.
#
# **Rovnice.** V elektrostatice je pole bodového náboje $q$ v počátku
#
# $$\mathbf{E}(\mathbf{r}) = \frac{q}{4\pi\varepsilon_0}\frac{\mathbf{r}}{|\mathbf{r}|^3},
# \qquad \mathbf{E} = -\nabla \phi, \qquad \phi(\mathbf{r}) = \frac{q}{4\pi\varepsilon_0 |\mathbf{r}|}$$
#
# Všimni si té struktury: skalární potenciál $\phi$, který se snadno ukládá, a vektorové pole
# získané z něj derivováním. Je to přesně vzorec $\mathbf{F} = -\nabla U$ z `02` §1 — stejná
# matematika, jiný název.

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
# Siločáry vedou od kladného náboje k zápornému a jsou nejhustší tam, kde je pole nejsilnější.
# Nic z tohohle nevyžadovalo sledovat náboje jednotlivě, jakmile bylo $\phi$ postavené — a
# o to jde. Na tomhle triku stojí i Particle-in-Cell (`11`): nanes částice na síť, vyřeš pole
# jednou, a pak tím polem postrč každou částici.

# %% [markdown]
# ## 2. Poissonova rovnice
#
# **Slovy.** Když víš, kde je náboj, kde je potenciál? Není to lokální otázka — náboj tady mění
# potenciál všude. Právě tahle nelokálnost dělá eliptické rovnice drahými a dělá z nich *řešení
# soustavy*, ne *postup v čase*.
#
# **Rovnice.**
#
# $$\nabla^2 \phi = -\frac{\rho}{\varepsilon_0}$$
#
# Je to eliptický případ z `01_math_toolkit` §6: žádný čas, informace všude najednou a okrajová
# podmínka vyžadovaná na každé části hranice.
#
# **Kód.** Diskretizuj Laplaceův operátor kompaktním pětibodovým stencilem, což z PDR udělá
# řídkou lineární soustavu $A\phi = b$, a vyřeš ji přímo.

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
# Residuum je na úrovni zaokrouhlovací chyby: přímé řešení splňuje diskrétní rovnici přesně.
# Jakákoli zbývající chyba je chyba *diskretizace* — mezera mezi pětibodovým stencilem a
# skutečným Laplaceovým operátorem — ne chyba řešiče. Držet tyhle dvě věci oddělené je zásadní,
# když se simulace rozchází s realitou.
#
# Varování k ceně: tahle matice má $(n-2)^2$ neznámých, takže přímé řešení škáluje špatně.
# Při $n = 1000$ je už nepoužitelné, a proto skutečné kódy používají multigrid nebo sdružené
# gradienty (Scherer §5.6).

# %% [markdown]
# ## 3. Lorentzova síla
#
# **Slovy.** Elektrická pole tlačí náboje podél pole. Magnetická pole je tlačí *do boku* —
# kolmo na pole i na pohyb — takže nekonají práci a nemohou změnit velikost rychlosti částice,
# jen její směr. Dohromady vyrábějí spirálové a driftové pohyby, ze kterých je udělaná celá
# fyzika plazmatu.
#
# **Rovnice.**
#
# $$\mathbf{F} = q\left(\mathbf{E} + \mathbf{v} \times \mathbf{B}\right)$$
#
# **Kód.** Náboj v homogenním $\mathbf{B}$ podél $z$ a homogenním $\mathbf{E}$ podél $x$.
# Postrč ho stejnou myšlenkou velocity Verletu jako v `06`.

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
# Drift je kolmý na **obojí**, $\mathbf{E}$ i $\mathbf{B}$ — s $\mathbf{E}$ podél $x$ a
# $\mathbf{B}$ podél $z$ míří podél $-y$ — a jeho rychlost je
# $(\mathbf{E} \times \mathbf{B}) / |\mathbf{B}|^2$, nezávisle na náboji, hmotnosti a rychlosti.
# Všechny částice driftují společně, a proto tenhle pohyb nenese žádný proud a je v
# magnetizovaném plazmatu tak důležitý. Sešit `11` takhle postrkuje miliony částic poli, která
# si částice vyrábějí samy.
#
# Naměřený drift leží asi 3 % pod teorií. Ta mezera je integrátor, ne fyzika: tenhle push
# zachází s magnetickou silou jako s každou jinou silou, jenže magnetická síla má vyrobit čistou
# *rotaci*, a tu žádné obyčejné schéma založené na Taylorově rozvoji přesně nereprodukuje.
# Standardní oprava je **Borisův pusher**, který krok rozdělí na elektrické půlkopnutí, přesnou
# rotaci a druhé půlkopnutí — čímž udělá gyropoloměr přesným pro libovolný časový krok. Sešit
# `11` ho používá, protože PIC kódy běží miliony kroků a 3% chyba na orbitu se přežít nedá.

# %% [markdown]
# ## 4. Materiálová derivace — myšlenka, po které Lagrange zapadne
#
# **Tohle je nejdůležitější sekce tohohle sešitu.** Když bude třeba, přečti si ji dvakrát.
#
# **Slovy.** Teplotu řeky se dá měřit dvěma způsoby.
#
# - Stoj na břehu s teploměrem ve vodě na jednom pevném místě. Měříš $\partial T/\partial t$ —
#   jak se mění teplota *na tom místě*. To je **Eulerovský** pohled: pevná síť, hmota protékající
#   skrz.
# - Sedni si do loďky, nech se nést proudem a drž teploměr přes okraj. Měříš
#   $\mathrm{D}T/\mathrm{D}t$ — jak se mění teplota *té vody, se kterou cestuješ*. To je
#   **Lagrangeovský** pohled: síť se pohybuje s látkou.
#
# Vycházejí různá čísla a obě jsou správná. Jestli je řeka po proudu teplá a proti proudu
# studená, ale v čase se nemění, člověk na břehu naměří přesně nulu, zatímco člověk v loďce
# sleduje, jak teploměr soustavně stoupá.
#
# **Rovnice.** Rozdíl mezi nimi je celý způsobený pohybem:
#
# $$\frac{\mathrm{D}}{\mathrm{D}t} = \underbrace{\frac{\partial}{\partial t}}_{\text{lokální změna}} + \underbrace{(\mathbf{u}\cdot\nabla)}_{\text{advekce}}$$
#
# Ten člen navíc je důvod, proč Eulerovské kódy potřebují protiproudé schéma a limitery toku
# (`13`) a proč Lagrangeovské ne — ty žádný advekční člen nemají, protože se pohybují s
# $\mathbf{u}$. Ta výhoda dělá staggered Lagrangeovskou hydrodynamiku (`18`) přitažlivou a cenou
# je, že se síť zamotá, což je přesně to, proč existuje ALE (`19`).
#
# **Kód.** Teplotní pole, které je v čase úplně ustálené, a tekutina protékající skrz
# konstantní rychlostí.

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
# Eulerovský pozorovatel hlásí „nic se neděje". Lagrangeovský pozorovatel hlásí silné zahřívání
# a ochlazování. Ani jeden se nemýlí; odpovídají na jiné otázky.
#
# **Praktický důsledek.** Když si rovnice napíšeš v Eulerovském rámci, musíš diskretizovat člen
# $(\mathbf{u}\cdot\nabla)$, a ten člen je zdrojem v podstatě každé numerické bolesti v `13` a
# `16` — numerická difúze, oscilace, limitery, CFL podmínky. Když si je napíšeš v Lagrangeovském
# rámci, ten člen zmizí a místo toho se ti síť deformuje, až je k nepoužití. ALE (`19`) je
# inženýrský kompromis: hýbej sítí s tekutinou, ale když se moc zdeformuje, šťouchni ji zpátky
# a interpoluj.

# %% [markdown]
# ## 5. Veličiny kontinua a zákony zachování
#
# **Slovy.** Hydrodynamika nahrazuje částice třemi poli: hustotou $\rho$ (kolik hmoty na objem),
# rychlostí $\mathbf{u}$ (kam to jde) a tlakem $p$ (jak silně to tlačí). Každá rovnice v části
# 4 je účetní tvrzení o jednom z nich: *jediný způsob, jak se mění množství X uvnitř oblasti,
# je že X protéká přes hranici*.
#
# **Rovnice.** V integrálním tvaru, pro pevný objem $V$:
#
# $$\frac{\mathrm{d}}{\mathrm{d}t}\int_V \rho\, \mathrm{d}V = -\oint_{\partial V} \rho\mathbf{u}\cdot\mathbf{n}\, \mathrm{d}S$$
#
# Aplikuj Gaussovu větu (`01_math_toolkit` §5) a nech objem se smrsknout, a dostaneš
# diferenciální tvar:
#
# $$\frac{\partial \rho}{\partial t} + \nabla\cdot(\rho\mathbf{u}) = 0$$
#
# **Na kterém tvaru záleží.** Integrální je ten poctivý: platí přesně pro libovolnou oblast
# libovolné velikosti. Diferenciální vyžaduje, aby byla pole diferencovatelná, a na rázové vlně
# nejsou. Proto metody konečných objemů (`13`) diskretizují integrální tvar a rázy trefí,
# zatímco naivní konečné diference na diferenciálním tvaru ne.
#
# **Kód.** Advektuj hrbol hustoty a ověř, že se celková hmota zachovává až na zaokrouhlovací
# chybu.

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
# Hmota se zachovává na dvanáct číslic — a ne proto, že by bylo schéma přesné. Není; hrbol se
# viditelně rozmazal. Zachování platí kvůli *tvaru* aktualizace: cokoli opustí buňku $i$ přes
# pravou stěnu, je přesně to, co vstoupí do buňky $i+1$ přes levou, takže se suma teleskopicky
# zkrátí. To je záruka metody konečných objemů a je strukturní, ne numerická. Sešit `13` na
# tom staví pořádně.

# %% [markdown]
# ## 6. Stavová rovnice a rychlost zvuku
#
# **Slovy.** Zachování hmoty, hybnosti a energie dává tři rovnice, ale čtyři neznámé ($\rho$,
# $\mathbf{u}$, $E$, $p$). Chybějící vztah je tvrzení o samotném materiálu: stlač mě takhle a
# já se opřu takhle. To je **stavová rovnice** a je to místo, kudy do jinak čistého účetnictví
# vstupuje fyzika té látky.
#
# **Rovnice.** Pro ideální plyn
#
# $$p = (\gamma - 1)\rho\varepsilon$$
#
# kde $\varepsilon$ je měrná vnitřní energie a $\gamma$ poměr měrných tepel ($5/3$ pro
# jednoatomový, $7/5$ pro dvouatomový plyn). Z toho plyne rychlost zvuku:
#
# $$c = \sqrt{\left(\frac{\partial p}{\partial \rho}\right)_{\!s}} = \sqrt{\frac{\gamma p}{\rho}}$$
#
# **Proč na $c$ numericky záleží.** Je to nejvyšší rychlost, kterou se v tekutině šíří
# informace, takže určuje CFL mez (`01_math_toolkit` §7) pro každé explicitní hydrodynamické
# schéma: $\Delta t \le \Delta x / (|u| + c)$. Horká, rychle se pohybující oblast kdekoli
# v doméně škrtí časový krok všude.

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
# U ideálního plynu je rychlost zvuku nezávislá na hustotě — závisí jen na vnitřní energii.
# Skutečné materiály tak laskavé nejsou: sešit `21` probírá tabelované stavové rovnice, kde
# $p$ a $c$ vznikají interpolací naměřených dat a kde fázové přechody dělají s $c$ nepříjemné
# věci.

# %% [markdown]
# ## 7. Proč jsou rázové vlny nevyhnutelné
#
# **Slovy.** V plynu závisí rychlost, kterou se šíří porucha, na stavu toho plynu. Horké,
# stlačené oblasti nesou signál rychleji než studené a řídké. Takže zadek stlačovací vlny
# dohání její čelo. Profil se strmí, a strmí, a za konečný čas by řešení muselo být
# vícehodnotové — což nejde, takže příroda místo toho vloží nespojitost. To je rázová vlna.
#
# **Rovnice.** Nejjednodušším modelem je neviskózní Burgersova rovnice, kde rychlost vlny *je*
# to řešení:
#
# $$\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} = 0$$
#
# Vysoké části $u$ se pohybují doprava rychleji než nízké. Neexistuje způsob, jak by se tohle
# nerozbilo.
#
# **Kód.** Začni hladkou sinusovkou a sleduj, jak se z ní stane pila.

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
# Vlna se strmí, až se v $t = 1$ stane sklon v $x = \pi$ svislým. Za tím bodem už klasické
# řešení neexistuje vůbec: PDR v diferenciálním tvaru nemá odpověď a smysl dává jen
# **integrální** tvar zákona zachování. To je přesně okamžik, kdy diferenciální úvaha z §5
# selže a rámec konečných objemů se stane povinným, ne jen pohodlným.
#
# Tři důsledky, které pohánějí celou část 4:
#
# 1. Schémata musí být **konzervativní** (postavená na tocích), jinak konvergují k rázu
#    pohybujícímu se špatnou rychlostí — ke špatné odpovědi, která pořád vypadá věrohodně.
# 2. Schémata vysokého řádu u nespojitostí **oscilují**. Limitery toku (`13`) existují proto,
#    aby to potlačily, aniž by zničily přesnost v hladkých oblastech.
# 3. Lagrangeovská schémata (`18`) si síť do rázu stlačí, což je zároveň nejlepší možné
#    rozlišení a recept na zamotání sítě.

# %% [markdown]
# ## 8. Cvičení
#
# 1. Řešení Poissonovy rovnice v §2 použilo přímou řídkou faktorizaci. Změř čas pro
#    $n = 32, 64, 128, 256$ a urči exponent škálování. Porovnej s $\mathcal{O}(n^2)$ počtem
#    neznámých — proč je exponent větší?
# 2. V §3 dej částici počáteční rychlost i podél $\mathbf{B}$. Čím se trajektorie stane? Ověř,
#    že složka rychlosti podél $\mathbf{B}$ je přesně konstantní, a vysvětli proč z
#    $\mathbf{F} = q\mathbf{v}\times\mathbf{B}$.
# 3. §4 použila homogenní proudění. Nech $u$ záviset na $x$ a ukaž, že materiálová derivace
#    zachytí druhý efekt: částice tekutiny se teď navíc natahuje nebo stlačuje. Kterému členu
#    v $\partial_t \rho + \nabla\cdot(\rho\mathbf{u}) = 0$ to odpovídá?
# 4. Pusť Burgersův solver za $t = 1$ a změř polohu rázu v čase. Porovnej s
#    Rankineovou-Hugoniotovou rychlostí $s = (u_L + u_R)/2$. Pak to schválně rozbij: vyřeš
#    *ne*konzervativní tvar $u_t + u u_x = 0$ se stejným protiproudým schématem a ukaž, že se
#    ráz pohybuje špatnou rychlostí.
#
# ## 9. Reference
#
# - Kuchařík, *Fluid Simulations of Laser-Produced Plasmas* (`refs/PF2/main.pdf`) — str. 3–8
#   zavádějí veličiny kontinua, Eulerovy rovnice a uzávěr stavovou rovnicí přesně tak, jak se
#   používají tady; rozlišení Lagrange/Euler z §4 je jeho ústředním tématem.
# - Kuchařík, *Computational Fluid Dynamics* (`refs/PF2/cfd.pdf`) — motivace a Eulerovský rámec.
# - Scherer, *Computational Physics*, 3. vyd. — kap. 18 (elektrostatika a Poissonova rovnice,
#   včetně §18.1.2 o numerických metodách), kap. 19 (advekční rovnice).
# - Klimo, *Počítačová fyzika 1*, přednášky 7–8 (`refs/2025/lekce7.pptx`, `lekce8.pptx`) —
#   Maxwellovy rovnice a pole z §1 a §3.
