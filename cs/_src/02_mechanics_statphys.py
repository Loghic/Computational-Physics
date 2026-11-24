# %% [markdown]
# # 02 — Mechanika a statistická fyzika
#
# **K čemu to je.** Molekulární dynamika i Monte Carlo stojí na stejné malé hromádce klasické
# fyziky: síly plynou z potenciálů, energie se zachovává, teplota není vlastnost částice ale
# davu a Boltzmannův faktor rozhoduje, jak se dav rozdělí. Pokud ti tyhle věty jsou povědomé,
# ale ne *použitelné* — pokud bys ani jednu nedokázal spočítat — tenhle sešit tu mezeru zaplní.
#
# Každý pojem tady dostane kód, ne jen vzorec. Nad vzorcem se dá pokývat; u čísla musíš mít
# pravdu.
#
# **Předpoklady:** `01_math_toolkit` §1–§4.
# **Navazuje na to:** `06`/`07` (molekulární dynamika), `08`/`09` (Monte Carlo a Metropolis),
# `05` (chaos — kde se zachování energie potká s citlivostí na počáteční podmínky).

# %%
import numpy as np
import matplotlib.pyplot as plt

from cfphys.md import cubic_lattice, lj_forces, lj_potential, remove_drift, run, kinetic_energy
from cfphys.util import use_style

use_style()
rng = np.random.default_rng(42)

# %% [markdown]
# ## 1. Síla je minus sklon potenciálu
#
# **Slovy.** Potenciál je krajina. Míč na svahu se kutálí dolů a čím je svah strmější, tím je
# tlačen silněji. To je celý obsah $\mathbf{F} = -\nabla U$: síla míří po nejstrmějším spádu
# energie a její velikost je rovna sklonu.
#
# **Rovnice.**
#
# $$\mathbf{F} = -\nabla U, \qquad\text{v 1D}\qquad F(x) = -\frac{\mathrm{d}U}{\mathrm{d}x}$$
#
# To minus je celá fyzika: systémy se pohybují tak, aby *snížily* svoji energii. Kde je sklon
# nulový, síla mizí — tam je rovnováha, stabilní pokud se potenciál v tom místě zakřivuje
# nahoru, nestabilní pokud dolů.
#
# **Kód.** Vezmi Lennard-Jonesův potenciál ze sešitu `06` a ověř, že analytická síla je
# opravdu záporná numerická derivace.

# %%
def lj_force_analytic(r, rcut=2.5):
    """Magnitude of the LJ force, from differentiating 4(r^-12 - r^-6) by hand."""
    return np.where(r < rcut, 24.0 * (2.0 * r**-13.0 - r**-7.0), 0.0)


r = np.linspace(0.9, 2.4, 400)
h = 1e-6
force_numeric = -(lj_potential(r + h) - lj_potential(r - h)) / (2 * h)   # central difference, 01 §2
force_analytic = lj_force_analytic(r)

print(f"max |analytic - numeric| force: {np.abs(force_analytic - force_numeric).max():.2e}")

r_min = 2.0 ** (1 / 6)
fig, ax = plt.subplots()
ax.plot(r, lj_potential(r), label="$U(r)$")
ax.plot(r, force_analytic, label="$F(r) = -\\mathrm{d}U/\\mathrm{d}r$")
ax.axvline(r_min, color="grey", ls=":", lw=1)
ax.axhline(0, color="k", lw=0.5)
ax.annotate("$U$ at its minimum\n$\\Rightarrow$ $F = 0$", xy=(r_min, 0), xytext=(1.45, 2.0),
            arrowprops=dict(arrowstyle="->", lw=1), fontsize=9)
ax.set(xlabel="$r$", ylabel="", ylim=(-3, 5), title="Force is minus the slope")
ax.legend()
plt.show()

# %% [markdown]
# Všimni si, kde je síla nulová: přesně na dně jámy, $r = 2^{1/6} \approx 1{,}122$. Uvnitř je
# síla kladná (odpuzování, tlačí dvojici od sebe), vně záporná (přitahování, táhne je k sobě).
# Dvě částice puštěné z klidu v libovolné vzdálenosti budou kolem tohohle bodu kmitat donekonečna
# — a přesně to je dvoučásticový test konvergence použitý v `06` §6.

# %% [markdown]
# ## 2. Fázový prostor
#
# **Slovy.** Stav klasické částice není její poloha. Samotná poloha ti neřekne, co bude dál —
# potřebuješ i rychlost. Dvojice $(x, v)$ je stav a prostor všech takových dvojic je **fázový
# prostor**. Simulace je křivka v něm.
#
# **Proč tě to má zajímat.** Tři důvody, všechny se vrátí později:
#
# 1. Křivka je určená: jeden bod fixuje celou budoucnost i celou minulost.
# 2. Křivky se nikdy nekříží. Kdyby se dvě zkřížily, měl by průsečík dvě budoucnosti.
# 3. U konzervativního systému leží každá křivka na ploše konstantní energie. Proto ti graf ve
#    fázovém prostoru okamžitě poví, jestli ti integrátor lže.
#
# **Kód.** Harmonický oscilátor $U = \tfrac{1}{2}kx^2$, což je každé minimum potenciálu, když
# se na něj podíváš dost zblízka.

# %%
def oscillator_phase_curve(x0, v0, k=1.0, n=400):
    """Exact trajectory of a unit-mass harmonic oscillator."""
    omega = np.sqrt(k)
    t = np.linspace(0, 2 * np.pi / omega, n)
    return x0 * np.cos(omega * t) + v0 / omega * np.sin(omega * t), \
           -x0 * omega * np.sin(omega * t) + v0 * np.cos(omega * t)


fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for x0 in (0.4, 0.8, 1.2, 1.6):
    x, v = oscillator_phase_curve(x0, 0.0)
    energy = 0.5 * x0**2
    axes[0].plot(x, v, label=f"$E$ = {energy:.2f}")
axes[0].set(xlabel="$x$", ylabel="$v$", title="Harmonic oscillator: nested closed curves")
axes[0].set_aspect("equal")
axes[0].legend(fontsize=8)

# the pendulum: same idea, but the potential is not a parabola
def pendulum_field(theta, omega):
    return omega, -np.sin(theta)


T, W = np.meshgrid(np.linspace(-2 * np.pi, 2 * np.pi, 400), np.linspace(-3, 3, 400))
energy_pendulum = 0.5 * W**2 - np.cos(T)
axes[1].contour(T, W, energy_pendulum, levels=np.linspace(-1, 4, 18), linewidths=0.9)
axes[1].contour(T, W, energy_pendulum, levels=[1.0], colors="crimson", linewidths=1.8)
axes[1].set(xlabel=r"$\theta$", ylabel=r"$\dot\theta$",
            title="Pendulum: closed orbits inside, running solutions outside")
plt.tight_layout()
plt.show()

# %% [markdown]
# Červená křivka vpravo je **separatrisa** — energie přesně stačící dosáhnout vrcholu kyvu.
# Uvnitř kyvadlo kmitá sem a tam, vně přepadne přes vrchol a rotuje dál. Chování se kvalitativně
# mění při jedné jediné energii. Sešit `05` je o tom, co se stane, když takový systém budíš a
# tyhle úhledné křivky se rozpustí.

# %% [markdown]
# ## 3. Zachování energie a proč je to ta diagnostika
#
# **Slovy.** Celková energie je kinetická plus potenciální, $E = \tfrac{1}{2}m v^2 + U(x)$,
# a pro izolovaný systém se nemění. Nic v numerické metodě to nevynucuje — je to vlastnost
# skutečného řešení, kterou dobré schéma přibližně zdědí a špatné zničí. Právě proto je to
# dokonalý test: znáš správnou odpověď, aniž bys znal řešení.
#
# **Kód.** Tentýž oscilátor, integrovaný dvěma způsoby.

# %%
def integrate_oscillator(method, dt, steps, x0=1.0, v0=0.0):
    x, v = x0, v0
    out = np.empty((steps + 1, 3))
    for i in range(steps + 1):
        out[i] = (x, v, 0.5 * v**2 + 0.5 * x**2)
        if method == "euler":
            x, v = x + dt * v, v - dt * x
        else:                                  # velocity Verlet, a = -x
            v_half = v - 0.5 * dt * x
            x = x + dt * v_half
            v = v_half - 0.5 * dt * x
    return out


euler = integrate_oscillator("euler", 0.1, 400)
verlet = integrate_oscillator("verlet", 0.1, 400)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(euler[:, 0], euler[:, 1], lw=0.9, label="explicit Euler")
axes[0].plot(verlet[:, 0], verlet[:, 1], lw=0.9, label="velocity Verlet")
axes[0].set(xlabel="$x$", ylabel="$v$", title="Phase space tells you immediately")
axes[0].set_aspect("equal")
axes[0].legend(fontsize=8)

t = np.arange(401) * 0.1
axes[1].plot(t, euler[:, 2], label="explicit Euler")
axes[1].plot(t, verlet[:, 2], label="velocity Verlet")
axes[1].set(xlabel="time", ylabel="total energy", title="Energy: spiralling out vs bounded")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"Euler  energy after 400 steps: {euler[-1, 2]:.4f}  (started at 0.5000)")
print(f"Verlet energy after 400 steps: {verlet[-1, 2]:.4f}")

# %% [markdown]
# Eulerova orbita se stáčí ven — přidává energii, která tam není. Verletova orbita je uzavřená
# křivka trochu jiná než ta skutečná, procházená donekonečna. Je to stejné srovnání jako
# `06` §5, jen osekané na dvě proměnné, abys viděl tu geometrii.

# %% [markdown]
# ## 4. Teplota je průměrná kinetická energie
#
# **Slovy.** Jedna částice teplotu nemá. Teplota je tvrzení o populaci: kolik kinetické energie
# její členové nesou *v průměru*. Když něco zahřeješ, nezměnil jsi povahu žádné jedné molekuly
# — rozhýbal jsi celý dav rychleji.
#
# **Rovnice.** Ekvipartiční teorém říká, že každý kvadratický stupeň volnosti nese v průměru
# $\tfrac{1}{2}k_B T$. $N$ částic ve 3D má $3N$ takových stupňů, takže
#
# $$\left\langle \sum_i \tfrac{1}{2} m v_i^2 \right\rangle = \frac{3N}{2} k_B T
# \qquad\Longrightarrow\qquad T = \frac{2 \langle E_{\text{kin}} \rangle}{3 N k_B}$$
#
# V bezrozměrných jednotkách ($k_B = m = 1$) je to prostě $T = 2E_{\text{kin}} / 3N$. Tímhle
# vzorcem hlásí teplotu každý MD kód — včetně `cfphys`.
#
# **Výhrada, kterou si zvnitřni.** Okamžitá hodnota fluktuuje a fluktuace nezmizí tím, že budeš
# simulovat déle — konverguje jen *průměr*. Relativní fluktuace klesají jako $1/\sqrt{N}$, a
# proto je MD se 100 částicemi hlučná a MD se 100 000 ne. V kanonickém souboru je velikost
# těch fluktuací
#
# $$\frac{\sigma_T}{\langle T \rangle} = \sqrt{\frac{2}{3N}}$$
#
# jenže obyčejná MD kanonická *není* — drží pevnou celkovou energii, takže kinetická a
# potenciální energie musí jedna druhé ustupovat a kinetické fluktuace vyjdou menší. §6 se
# k tomu rozlišení vrátí pořádně.

# %%
def temperature(vel):
    """Instantaneous temperature from velocities, reduced units."""
    return 2.0 * kinetic_energy(vel) / (3.0 * len(vel))


pos, box = cubic_lattice(6, 0.8)                       # 216 particles
vel = remove_drift(rng.normal(0, np.sqrt(1.4), size=pos.shape))
force_fn = lambda p: lj_forces(p, box)
pos, vel, hist = run(pos, vel, 0.004, 4000, force_fn, sample_every=10)

t = hist["step"] * 0.004
T_inst = 2.0 * hist["kinetic"] / (3.0 * len(pos))
settled = t > 4.0

fig, ax = plt.subplots()
ax.plot(t, T_inst, lw=0.8, label="instantaneous")
ax.axhline(T_inst[settled].mean(), color="crimson",
           label=f"mean after equilibration = {T_inst[settled].mean():.3f}")
ax.set(xlabel="time", ylabel="temperature", title="Temperature fluctuates; its average does not")
ax.legend(fontsize=8)
plt.show()

n_particles = len(pos)
rel = T_inst[settled].std() / T_inst[settled].mean()
canonical = np.sqrt(2 / (3 * n_particles))

print(f"N = {n_particles}")
print(f"mean T                       : {T_inst[settled].mean():.4f}")
print(f"relative spread, measured    : {rel:.4f}")
print(f"relative spread, canonical   : {canonical:.4f}")

# Lebowitz-Percus-Verlet: at fixed energy the spread is reduced by the heat capacity,
#   (sigma_T / T)^2 = (2 / 3N) (1 - 3 / (2 c_V)),   c_V per particle in units of k_B
ratio = (rel / canonical) ** 2
c_v = 3 / (2 * (1 - ratio))
print(f"\nimplied heat capacity c_V    : {c_v:.2f} k_B per particle")
print(f"ideal gas would give         : 1.50 k_B per particle")

# %% [markdown]
# Naměřený rozptyl je viditelně **menší** než kanonická předpověď, a ta mezera není chyba — je
# to informace. Při pevné celkové energii se kinetická fluktuace nahoru musí zaplatit z
# potenciální energie a systém se brání. Lebowitzův-Percusův-Verletův vztah to dělá kvantitativním,
#
# $$\left(\frac{\sigma_T}{\langle T\rangle}\right)^{2} = \frac{2}{3N}\left(1 - \frac{3k_B}{2c_V}\right)$$
#
# takže když vzorec pustíš pozpátku, změna měření fluktuací se změní v měření **tepelné
# kapacity**. Hodnota, která vyjde — kolem 2,3 $k_B$ na částici — je pro hustou
# Lennard-Jonesovu kapalinu rozumná, pohodlně nad 1,5 $k_B$ ideálního plynu, protože kapalina
# ukládá energii i do potenciálu, nejen do pohybu.
#
# Tohle je první ochutnávka opakujícího se motivu: ve statistické fyzice nejsou fluktuace šum,
# který se má vyprůměrovat. *Jsou* to termodynamické odezvové funkce.
#
# Všimni si taky, že teplota *klesla* z 1,4, na kterou byla nastavena: mřížka roztála a energie
# na její rozbití šla z kinetické zásoby. Energie se zachovala; teplota ne.

# %% [markdown]
# ## 5. Maxwellovo-Boltzmannovo rozdělení, jak vzniká
#
# **Slovy.** Srážky rychlosti nejen znáhodní — znáhodní je do jednoho konkrétního tvaru, a to
# bez ohledu na to, odkud začneš. Ten tvar je Maxwellovo-Boltzmannovo rozdělení. Je to
# nejpřesvědčivější ukázka toho, že statistická fyzika je o *atraktorech*, ne o předpokladech.
#
# **Rovnice.** Pro rychlost $v$ ve 3D při teplotě $T$ (s $m = k_B = 1$):
#
# $$f(v) = 4\pi v^2 \left(\frac{1}{2\pi T}\right)^{3/2} \exp\!\left(-\frac{v^2}{2T}\right)$$
#
# Faktor $v^2$ je geometrie — velkých rychlostí je víc způsobů, jak jich dosáhnout, než malých
# — a ta exponenciála je Boltzmannův faktor z §7. Jejich součin dává charakteristický
# nesouměrný vrchol.
#
# **Kód.** Nastartuj každou částici s *přesně stejnou rychlostí* a náhodným směrem. Dál od
# Maxwella-Boltzmanna se dostat nedá. A pak to prostě nech běžet.

# %%
def maxwell_boltzmann_pdf(v, T):
    return 4 * np.pi * v**2 * (1 / (2 * np.pi * T)) ** 1.5 * np.exp(-v**2 / (2 * T))


n_side, speed0 = 6, 1.8
pos, box = cubic_lattice(n_side, 0.75)
directions = rng.normal(size=pos.shape)
directions /= np.linalg.norm(directions, axis=1, keepdims=True)
vel = remove_drift(speed0 * directions)                 # every speed identical
speeds_initial = np.linalg.norm(vel, axis=1).copy()

force_fn = lambda p: lj_forces(p, box)
snapshots = {}
for label, n_steps in [("after 50 steps", 50), ("after 500 steps", 450), ("after 4000 steps", 3500)]:
    pos, vel, _ = run(pos, vel, 0.004, n_steps, force_fn, sample_every=n_steps)
    snapshots[label] = np.linalg.norm(vel, axis=1).copy()

T_final = temperature(vel)
grid = np.linspace(0, 4, 300)

fig, axes = plt.subplots(1, 4, figsize=(13, 3.0), sharey=True)
axes[0].hist(speeds_initial, bins=25, range=(0, 4), density=True, color="0.7")
axes[0].set(title="start: one speed only", xlabel="speed", ylabel="density")
for ax, (label, sp) in zip(axes[1:], snapshots.items()):
    ax.hist(sp, bins=25, range=(0, 4), density=True, color="0.7")
    ax.plot(grid, maxwell_boltzmann_pdf(grid, T_final), "crimson", lw=1.8)
    ax.set(title=label, xlabel="speed")
plt.tight_layout()
plt.show()

print(f"final temperature from equipartition: {T_final:.3f}")
print(f"red curve is Maxwell-Boltzmann at that T — nothing was fitted")

# %% [markdown]
# Nic v kódu o Maxwellovi-Boltzmannovi neví. Simulace jen pořád dokola aplikovala
# $\mathbf{F} = m\mathbf{a}$ s Lennard-Jonesovou silou. To rozdělení je to, co deterministická
# mechanika s davem *udělá*, když dostane čas. Tohle je fyzikální obsah ergodické hypotézy, o
# kterou se sešit `09` opírá při zdůvodnění Monte Carla.

# %% [markdown]
# ## 6. Soubory: NVE a NVT
#
# **Slovy.** **Soubor** (ensemble) je tvrzení o tom, co držíš pevné.
#
# - **Mikrokanonický (NVE)** — pevný počet částic, objem a *energie*. Zatavená, dokonale
#   izolovaná krabice. Tohle dělá obyčejná MD, protože Newtonovy rovnice zachovávají energii.
#   Teplota je výstup a fluktuuje.
# - **Kanonický (NVT)** — pevný počet částic, objem a *teplota*. Krabice v kontaktu s velkou
#   tepelnou lázní. Energie je výstup a fluktuuje. Tohle je skoro každý skutečný experiment a
#   tohle vzorkuje Metropolisovo Monte Carlo (`09`) přímo.
#
# Realizovat NVT v MD vyžaduje **termostat**: úpravu dynamiky, která vyměňuje energii s
# pomyslnou lázní. Sešit `07` je probírá pořádně; tady je ten nejjednodušší správný,
# Andersenův — jednou za čas vyber částici a přelosuj její rychlost z Maxwella-Boltzmanna při
# cílové teplotě. Fyzikálně do ní prostě ťukla molekula z lázně.

# %%
def run_andersen(pos, vel, dt, steps, force_fn, T_target, nu=1.0, rng=None, sample_every=10):
    """MD with an Andersen thermostat: stochastic collisions with a heat bath."""
    from cfphys.md import velocity_verlet
    rng = np.random.default_rng() if rng is None else rng
    forces, potential = force_fn(pos)
    rows = []
    for step in range(steps + 1):
        if step % sample_every == 0:
            k = kinetic_energy(vel)
            rows.append((step, k, potential, k + potential))
        if step < steps:
            pos, vel, forces, potential = velocity_verlet(pos, vel, forces, dt, force_fn)
            hit = rng.random(len(vel)) < nu * dt            # who collided with the bath
            vel[hit] = rng.normal(0, np.sqrt(T_target), size=(hit.sum(), 3))
    return pos, vel, np.array(rows)


pos0, box_e = cubic_lattice(5, 0.8)
vel0 = remove_drift(rng.normal(0, 1.0, size=pos0.shape))
ff_e = lambda p: lj_forces(p, box_e)

_, _, nve = run_andersen(pos0.copy(), vel0.copy(), 0.004, 5000, ff_e, 1.0, nu=0.0,
                         rng=np.random.default_rng(1), sample_every=20)
_, _, nvt = run_andersen(pos0.copy(), vel0.copy(), 0.004, 5000, ff_e, 1.0, nu=2.0,
                         rng=np.random.default_rng(1), sample_every=20)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for data, label in [(nve, "NVE (no thermostat)"), (nvt, "NVT (Andersen)")]:
    t_e = data[:, 0] * 0.004
    axes[0].plot(t_e, data[:, 3], lw=0.9, label=label)
    axes[1].plot(t_e, 2 * data[:, 1] / (3 * len(pos0)), lw=0.8, label=label)
axes[0].set(xlabel="time", ylabel="total energy", title="NVE fixes energy")
axes[1].axhline(1.0, color="k", ls=":", lw=1)
axes[1].set(xlabel="time", ylabel="temperature", title="NVT fixes temperature")
for ax in axes:
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

half = len(nve) // 2
print(f"NVE: energy std {nve[half:, 3].std():.4f}, temperature std "
      f"{(2 * nve[half:, 1] / (3 * len(pos0))).std():.4f}")
print(f"NVT: energy std {nvt[half:, 3].std():.4f}, temperature std "
      f"{(2 * nvt[half:, 1] / (3 * len(pos0))).std():.4f}")

# %% [markdown]
# Ten obchod je explicitní: NVE přišpendlí energii a nechá teplotu bloudit; NVT přišpendlí
# střední teplotu a nechá bloudit energii. Ani jedno není správnější — odpovídají na jiné
# otázky. Používej NVE, když chceš poctivou dynamiku, a NVT, když chceš rovnovážné střední
# hodnoty při teplotě, kterou sis zvolil.

# %% [markdown]
# ## 7. Boltzmannův faktor a entropie
#
# **Slovy.** Proč se systémy při dané teplotě usadí v určitých stavech? Kvůli soutěži.
# Nízkoenergetické stavy jsou jednotlivě pravděpodobnější, ale vysokoenergetických je obvykle
# mnohem víc na výběr. Teplota určuje směnný kurz mezi těmihle dvěma tlaky.
#
# **Rovnice.** Pravděpodobnost stavu s energií $E_i$ při teplotě $T$ je
#
# $$p_i = \frac{1}{Z} e^{-E_i / k_B T}, \qquad Z = \sum_j e^{-E_j / k_B T}$$
#
# a Shannonova entropie toho rozdělení je
#
# $$S = -k_B \sum_i p_i \ln p_i$$
#
# což je maximální, když je všechno stejně pravděpodobné, a nula, když je jeden stav jistý.
#
# **Proč je tohle klíčová rovnice celé sbírky.** Poměr dvou pravděpodobností,
# $p_j / p_i = e^{-(E_j - E_i)/k_B T}$, závisí jen na *rozdílu* energií — normalizace $Z$ se
# vykrátí. $Z$ je pro cokoli zajímavého beznadějné spočítat, takže právě tohle vykrácení dělá
# Metropolisovo Monte Carlo (`09`) vůbec možným.

# %%
def boltzmann(energies, T):
    w = np.exp(-(energies - energies.min()) / T)        # shift for numerical safety
    return w / w.sum()


def shannon_entropy(p):
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


levels = np.arange(5, dtype=float)                       # equally spaced levels 0..4
temps = np.logspace(-1, 1.3, 200)
populations = np.array([boltzmann(levels, T) for T in temps])
entropies = np.array([shannon_entropy(p) for p in populations])

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for i in range(len(levels)):
    axes[0].semilogx(temps, populations[:, i], label=f"$E$ = {levels[i]:.0f}")
axes[0].set(xlabel="temperature", ylabel="occupation probability",
            title="Cold: everyone in the ground state. Hot: everyone everywhere")
axes[0].legend(fontsize=8)

axes[1].semilogx(temps, entropies)
axes[1].axhline(np.log(len(levels)), color="crimson", ls="--", lw=1,
                label=f"$\\ln {len(levels)}$ = {np.log(len(levels)):.3f}, all states equal")
axes[1].set(xlabel="temperature", ylabel="Shannon entropy $S$", title="Entropy rises with temperature")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

for T_demo in (0.2, 1.0, 5.0):
    p = boltzmann(levels, T_demo)
    print(f"T = {T_demo:4.1f}   p = [{', '.join(f'{x:.3f}' for x in p)}]   S = {shannon_entropy(p):.3f}")

# %% [markdown]
# Dvě limity stojí za zapamatování. Když $T \to 0$, systém zamrzne do základního stavu a
# $S \to 0$: jeden stav, žádná nejistota. Když $T \to \infty$, každý stav je stejně
# pravděpodobný a $S \to \ln(\text{počet stavů})$: maximální nejistota. Všechno zajímavé se
# děje mezi tím, kde jsou energie a entropie srovnatelně důležité — a to je přesně volná
# energie $F = E - TS$, která pohání fázové přechody.
#
# Tatáž Shannonova entropie se objeví v sešitě `05` jako míra toho, jak důkladně chaotické
# zobrazení prozkoumává svůj atraktor. Je to tatáž veličina dělající tutéž práci: počítá, kolik
# možností je doopravdy ve hře.

# %% [markdown]
# ## 8. Cvičení
#
# 1. §4 ukázala relativní fluktuace teploty menší než kanonická předpověď. Ověř škálování:
#    spusť tutéž simulaci při $N = 64, 216, 512$ a vynes relativní rozptyl proti $N$ v log-log
#    souřadnicích. Jakou směrnici dostaneš? Vyjde tepelná kapacita u všech tří stejně?
# 2. Andersenův termostat v §6 má srážkovou frekvenci $\nu$. Co se stane s dynamikou, když
#    $\nu \to \infty$? Spočítej střední kvadratický posuv pro $\nu = 0{,}1, 1, 100$ a vysvětli,
#    proč termostat, který dobře řídí teplotu, může přesto zničit měření difúze.
# 3. Odvoď Maxwellovo-Boltzmannovo rozdělení rychlostí z Boltzmannova faktoru: začni od
#    $p(\mathbf{v}) \propto e^{-v^2/2T}$, převeď na rozdělení velikosti rychlosti vynásobením
#    povrchem koule o poloměru $v$ a znormuj. Svoji konstantu numericky ověř proti §5.
# 4. Pro pětihladinový systém z §7 spočítej střední energii $\langle E \rangle$ a tepelnou
#    kapacitu $C = \mathrm{d}\langle E\rangle / \mathrm{d}T$ jako funkce $T$. Tepelná kapacita
#    má vrchol — co určuje jeho polohu?
#
# ## 9. Reference
#
# - Scherer, *Computational Physics*, 3. vyd. — kap. 16 (termodynamické systémy; §16.1.3
#   pokrývá počáteční podmínky a střední teplotu přímo), kap. 15 (molekulární mechanika).
# - Stickler & Schachinger, *Basic Concepts in Computational Physics*, 2. vyd. — kapitoly
#   o statistické fyzice a molekulární dynamice.
# - Klimo, *Počítačová fyzika 1*, přednáška 2 (`refs/2025/lekce2.pptx`) — soubory a počáteční
#   podmínky; přednáška 3 (`lekce3.pptx`) — statisticko-fyzikální zasazení Monte Carla.
# - `refs/Literatura/Molecular Simulations: Fundamentals and Practice` — soubory a termostaty
#   do větší hloubky, než dává tenhle úvod.
