# %% [markdown]
# # 06 — Molekulární dynamika I: párové potenciály a velocity Verlet
#
# **K čemu metoda je.** Molekulární dynamika odpovídá na jednoduchou otázku: když znám sílu
# mezi každou dvojicí částic a vím, kde všechny začínají, kde budou později? Žádná statistika,
# žádná náhoda — integruješ Newtonovy rovnice pro pár set částic a necháš termodynamiku vyplynout
# z trajektorie. Je to nejpřímější simulační metoda v téhle sbírce a zároveň ta, jejíž způsoby
# selhání jsou nejpoučnější.
#
# **Předpoklady:** `01_math_toolkit` §1–§2 (Taylorův rozvoj, řád přesnosti),
# `02_mechanics_statphys` §1–§3 (Newtonovy zákony, fázový prostor, zachování energie).
# **Dál:** `07_md_thermostats_rdf` přidává řízení teploty a strukturní analýzu.
# **Srovnej s:** `09_metropolis_markov` dojde ke stejným rovnovážným středním hodnotám
# vzorkováním místo integrování.

# %%
import time

import numpy as np
import matplotlib.pyplot as plt

from cfphys.md import cubic_lattice, maxwell_velocities, remove_drift, lj_forces, lj_potential
from cfphys.md import velocity_verlet, kinetic_energy, run
from cfphys.util import observed_order, use_style

use_style()
rng = np.random.default_rng(2024)

# %% [markdown]
# ## 2. Teorie
#
# ### Párový potenciál
#
# Dva neutrální atomy se na dálku slabě přitahují a zblízka zuřivě odpuzují. Lennard-Jonesův
# potenciál je standardní levný model tohohle chování:
#
# $$U(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6}\right]$$
#
# - Člen $r^{-6}$ je **Londonova disperzní interakce** — přitahování fluktuujících dipólů.
#   Tenhle je fyzikálně odvozený.
# - Člen $r^{-12}$ je **Pauliho odpuzování** — elektronové obaly odmítají překryv. Exponent 12
#   nemá vůbec žádné fyzikální opodstatnění; byl zvolen proto, že je to druhá mocnina šestky,
#   a tak se levně počítá. Je strmý, a na tom jediném záleží.
#
# $\varepsilon$ určuje hloubku jámy a $\sigma$ vzdálenost, kde $U$ prochází nulou. Minimum leží
# v $r = 2^{1/6}\sigma \approx 1{,}122\,\sigma$.
#
# ### Bezrozměrné jednotky
#
# Všude níž klademe $\varepsilon = \sigma = m = 1$. Délky jsou pak v jednotkách $\sigma$,
# energie v jednotkách $\varepsilon$ a čas v jednotkách $\sigma\sqrt{m/\varepsilon}$. Není to
# lenost: drží to všechna čísla kolem jedničky, takže na první pohled poznáš, že je výsledek
# špatně, a znamená to, že jedna simulace popisuje argon, krypton i xenon najednou.
#
# ### Od potenciálu k pohybu
#
# Síla je minus gradient potenciálu — viz `01_math_toolkit` §4:
#
# $$\mathbf{F}_i = -\nabla_i U = \sum_{j \neq i} \frac{24\varepsilon}{r_{ij}^2}\left[2\left(\frac{\sigma}{r_{ij}}\right)^{12} - \left(\frac{\sigma}{r_{ij}}\right)^{6}\right]\mathbf{r}_{ij}$$
#
# a dál už je to jen $\mathbf{F} = m\mathbf{a}$, $N$-krát.
#
# ### Proč velocity Verlet, a ne něco „lepšího"
#
# Nasnadě je explicitní Eulerova metoda. Tady je to katastrofa a důvod je podstatný. Newtonovy
# rovnice jsou **hamiltonovské**: zachovávají energii a zachovávají objem ve fázovém prostoru.
# Explicitní Euler nezachovává ani jedno — každý krok do systému pumpuje energii, takže
# simulace, která má běžet milion kroků, místo toho uvaří.
#
# Velocity Verlet je **symplektická**: přesně zachovává mírně nesprávnou energii, která zůstává
# blízko té skutečné navždy. Chyba osciluje kolem konstanty místo aby se hromadila. Konkrétně
# krok vypadá takto:
#
# $$\mathbf{v}_{n+1/2} = \mathbf{v}_n + \tfrac{1}{2}\Delta t\, \mathbf{a}_n$$
# $$\mathbf{x}_{n+1} = \mathbf{x}_n + \Delta t\, \mathbf{v}_{n+1/2}$$
# $$\mathbf{v}_{n+1} = \mathbf{v}_{n+1/2} + \tfrac{1}{2}\Delta t\, \mathbf{a}_{n+1}$$
#
# — půl kopnutí, celý posun, pak druhá půlka kopnutí s *novými* silami. Je druhého řádu,
# časově reverzibilní a potřebuje jen jeden výpočet sil na krok. Runge-Kutta čtvrtého řádu je
# na krok přesnější a přesto pro dlouhé MD běhy nepoužitelná, protože není symplektická a stojí
# čtyři výpočty sil.
#
# ### Periodické okrajové podmínky a konvence nejbližšího obrazu
#
# Pár set částic v krabici je skoro celé povrch. Periodické okrajové podmínky to řeší: krabice
# se nekonečně dláždí a každá částice interaguje s *nejbližší kopií* každé jiné částice — to je
# konvence nejbližšího obrazu (minimum image):
#
# $$\Delta x \leftarrow \Delta x - L\,\mathrm{round}(\Delta x / L)$$
#
# Je konzistentní jedině tehdy, když pro cutoff platí $r_c < L/2$; jinak by částice viděla dva
# obrazy téhož souseda.
#
# ### Cutoff a proč se musí posunout
#
# $U$ klesá rychle, takže se ořezává na $r_c = 2{,}5\sigma$ (kde $U \approx -0{,}0163$, asi
# 1,6 % hloubky jámy). Ořezání ale nechává v potenciálu **skok**: dvojice přecházející přes
# $r_c$ vidí nespojitý skok energie, což do systému vnáší energii. Oprava je odečíst hodnotu
# v cutoffu,
#
# $$U_{\text{shift}}(r) = U(r) - U(r_c) \quad \text{pro } r < r_c,$$
#
# aby potenciál šel hladce k nule. §7 ukazuje, co se stane, když na to zapomeneš.

# %% [markdown]
# ## 3. Jádro algoritmu
#
# Všechno výše se smrskne do těchhle dvou funkcí. Jsou tu doslova okopírované z
# `cfphys/md/lj.py` a `cfphys/md/verlet.py` — tohle *je* ta metoda, zbytek sešitu se na ni jen
# dívá z různých stran.

# %%
def lj_forces_inline(pos, box, rcut=2.5, shift=True):
    """Forces on every particle and the total potential energy."""
    dr = pos[:, None, :] - pos[None, :, :]        # all pair separations, (N, N, dim)
    dr = dr - box * np.round(dr / box)            # minimum image
    r2 = np.einsum("ijk,ijk->ij", dr, dr)
    np.fill_diagonal(r2, np.inf)                  # no self-interaction

    inside = (r2 < rcut * rcut) & (r2 > 0.0)
    inv2 = np.zeros_like(r2)
    np.divide(1.0, r2, out=inv2, where=inside)    # masked: no divide by zero
    inv6 = inv2 ** 3

    coef = 24.0 * inv2 * inv6 * (2.0 * inv6 - 1.0)   # |F|/r for each pair
    forces = np.einsum("ij,ijk->ik", coef, dr)

    u = 4.0 * inv6 * (inv6 - 1.0)
    if shift:
        c6 = rcut ** -6.0
        u = np.where(inside, u - 4.0 * c6 * (c6 - 1.0), 0.0)
    return forces, 0.5 * float(np.sum(u))         # 0.5: every pair counted twice


def velocity_verlet_inline(pos, vel, forces, dt, force_fn):
    """One symplectic step: half kick, drift, recompute forces, half kick."""
    vel_half = vel + 0.5 * dt * forces
    pos = pos + dt * vel_half
    forces, potential = force_fn(pos)
    vel = vel_half + 0.5 * dt * forces
    return pos, vel, forces, potential


# the shared implementations agree with these to round-off
_p, _b = cubic_lattice(3, 0.8)
assert np.allclose(lj_forces_inline(_p, _b)[0], lj_forces(_p, _b)[0])
print("inline and cfphys implementations agree")

# %% [markdown]
# ## 4. Minimální spustitelný příklad
#
# 125 částic na kubické mřížce při bezrozměrné hustotě $\rho = 0{,}8$ a teplotě $T = 1{,}0$ —
# hustá Lennard-Jonesova kapalina, poblíž trojného bodu argonu.

# %%
n_side, density, temperature, dt = 5, 0.8, 1.0, 0.004

pos, box = cubic_lattice(n_side, density)
vel = remove_drift(maxwell_velocities(len(pos), temperature, rng=rng))
force_fn = lambda p: lj_forces(p, box)

print(f"N = {len(pos)} particles in a box of edge {box:.3f} sigma")
print(f"cutoff 2.5 < L/2 = {box / 2:.3f}  ->  minimum image is consistent")

pos, vel, history = run(pos, vel, dt, steps=3000, force_fn=force_fn, sample_every=10)
print(f"\nrun of 3000 steps = {3000 * dt:.1f} reduced time units")

# %% [markdown]
# ## 5. Chování a diagnostika
#
# Diagnostikou MD je průběh energie. Kinetická a potenciální energie se mají přelévat tam a zpět
# — mřížka taje a potenciální energie se mění na kinetickou — zatímco jejich **součet** zůstává
# plochý. Plochá celková energie je ten nejlepší důkaz, že je MD kód správně.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))

t = history["step"] * dt
axes[0].plot(t, history["kinetic"], label="kinetic")
axes[0].plot(t, history["potential"], label="potential")
axes[0].plot(t, history["total"], "k", lw=2, label="total")
axes[0].set(xlabel="time", ylabel="energy", title="Energy exchanges, total holds")
axes[0].legend()

e0 = history["total"][0]
axes[1].plot(t, (history["total"] - e0) / abs(e0))
axes[1].set(xlabel="time", ylabel="$(E - E_0) / |E_0|$",
            title="Relative drift: bounded, not growing")
plt.tight_layout()
plt.show()

drift = np.ptp(history["total"]) / abs(e0)
print(f"relative energy drift over the whole run: {drift:.3e}")
print(f"instantaneous temperature at the end:     {2 * history['kinetic'][-1] / (3 * len(pos)):.3f}")

# %% [markdown]
# Důležitý je pravý graf. Chyba bloudí uvnitř pásu a neuteče z něj — ten pás je ta „mírně
# nesprávná" energie, kterou symplektický integrátor zachovává přesně. Porovnej s explicitním
# Eulerem:

# %%
def run_euler(pos, vel, dt, steps, force_fn, sample_every=10):
    """Explicit Euler, for contrast only. Do not use this for anything real."""
    forces, potential = force_fn(pos)
    rows = []
    for step in range(steps + 1):
        if step % sample_every == 0:
            k = kinetic_energy(vel)
            rows.append((step, k + potential))
        pos_new = pos + dt * vel
        vel = vel + dt * forces
        pos = pos_new
        forces, potential = force_fn(pos)
    return np.array(rows)


p0, box2 = cubic_lattice(4, 0.6)
v0 = remove_drift(maxwell_velocities(len(p0), 0.5, rng=np.random.default_rng(7)))
ff = lambda p: lj_forces(p, box2)

_, _, hv = run(p0.copy(), v0.copy(), 0.002, 1500, ff, sample_every=10)
he = run_euler(p0.copy(), v0.copy(), 0.002, 1500, ff, sample_every=10)

fig, ax = plt.subplots()
ax.plot(hv["step"] * 0.002, hv["total"], label="velocity Verlet")
ax.plot(he[:, 0] * 0.002, he[:, 1], label="explicit Euler")
ax.set(xlabel="time", ylabel="total energy",
       title="Same timestep, same forces, same initial state")
ax.legend()
plt.show()

print(f"Verlet drift : {np.ptp(hv['total']) / abs(hv['total'][0]):.3e}")
print(f"Euler  drift : {np.ptp(he[:, 1]) / abs(he[0, 1]):.3e}")

# %% [markdown]
# Eulerovi energie roste bez omezení. Obě schémata mají lokální chybu
# $\mathcal{O}(\Delta t^2)$ — na papíře vypadají srovnatelně. Rozdíl je čistě strukturní: jedno
# respektuje geometrii hamiltonovského toku a druhé ne.

# %% [markdown]
# ## 6. Konvergence a stabilita
#
# Dvě oddělené otázky, které se často pletou:
#
# 1. **Jak přesná je trajektorie?** Velocity Verlet je druhého řádu: zmenši $\Delta t$ na
#    polovinu a chyba polohy po pevném čase má klesnout čtyřikrát.
# 2. **Jak velké smí $\Delta t$ být, než schéma selže?** To je mez stability, daná nejtužším
#    pohybem v systému — tady dvěma částicemi hluboko v odpudivém jádru.
#
# Pro (1) měř na **hladké** úloze: dvě částice kmitající v potenciálové jámě, nastartované
# poblíž minima tak, aby se jejich vzdálenost nikdy nepřiblížila k $r_c$. Tohle je podstatné.
# V plné kapalině naměřený řád spadne zhruba na 1, protože ořezaný potenciál nechává skok
# v *síle* na $r_c$ a každá dvojice, která ho překročí, dostane nehladké kopnutí. Řád je
# tvrzení o hladkých úlohách; ověř ho na hladké a pak schéma používej na drsné s vědomím, co
# umí.

# %%
box_c = 40.0                                   # large enough that the cutoff never matters
pos0 = np.array([[19.4, 20.0, 20.0], [20.6, 20.0, 20.0]])   # near the LJ minimum, 1.2 apart
vel0 = np.array([[0.0, 0.10, 0.0], [0.0, -0.10, 0.0]])      # a gentle bound oscillation
ff_c = lambda p: lj_forces(p, box_c)
t_final = 2.0


def integrate_to(dt):
    p, v = pos0.copy(), vel0.copy()
    f, _ = ff_c(p)
    for _ in range(round(t_final / dt)):
        p, v, f, _ = velocity_verlet(p, v, f, dt, ff_c)
    return p


reference = integrate_to(t_final / 163840)
dts = t_final / np.array([160, 320, 640, 1280, 2560])
errs = np.array([np.abs(integrate_to(dt) - reference).max() for dt in dts])

print(f"measured order: {observed_order(dts, errs):.3f}   (expect 2)")

fig, ax = plt.subplots()
ax.loglog(dts, errs, "o-", label="measured")
ax.loglog(dts, errs[0] * (dts / dts[0]) ** 2, "k--", lw=1, label="$\\mathcal{O}(\\Delta t^2)$")
ax.set(xlabel="$\\Delta t$", ylabel="max position error at $t = 2$",
       title="Velocity Verlet is second order in the trajectory")
ax.legend()
plt.show()

# %% [markdown]
# Teď (2): proskenuj časový krok a sleduj drift energie. Všimni si, že *trajektorie* je
# beznadějná dávno předtím, než je beznadějná *energie* — pár tisíc kroků a žádná MD trajektorie
# nesleduje tu skutečnou. To nevadí, protože MD se používá na statistické střední hodnoty, ne
# na předpovídání, kde bude částice 57. Zachování energie je ta veličina, která platit musí.

# %%
p0, box3 = cubic_lattice(4, 0.8)
v0 = remove_drift(maxwell_velocities(len(p0), 1.0, rng=np.random.default_rng(3)))
ff3 = lambda p: lj_forces(p, box3)

rows = []
for dt_scan in [0.001, 0.002, 0.004, 0.008, 0.012, 0.016, 0.02]:
    _, _, h = run(p0.copy(), v0.copy(), dt_scan, 600, ff3, sample_every=20)
    rows.append((dt_scan, np.ptp(h["total"]) / abs(h["total"][0])))
scan = np.array(rows)

fig, ax = plt.subplots()
ax.loglog(scan[:, 0], scan[:, 1], "o-")
ax.set(xlabel="$\\Delta t$", ylabel="relative energy drift",
       title="Usable timestep: drift grows like $\\Delta t^2$ until it doesn't")
plt.show()

for dt_scan, d in scan:
    flag = "  <- unusable" if d > 1e-2 else ""
    print(f"  dt = {dt_scan:.3f}   drift = {d:.2e}{flag}")

# %% [markdown]
# Obvyklá volba pro Lennard-Jonese je $\Delta t \approx 0{,}005$ v bezrozměrných jednotkách,
# což sken potvrzuje: drift zůstává kolem $10^{-4}$ a je tu bezpečnostní rezerva, než se věci
# začnou kazit.

# %% [markdown]
# ## 7. Způsoby selhání — rozbij to schválně
#
# Tři způsoby, jak z tohohle kódu dostat věrohodně vypadající nesmysl.

# %% [markdown]
# ### 7a. Časový krok za mezí stability
#
# Při příliš velkém $\Delta t$ udělá částice krok hluboko do odpudivého jádra svého souseda,
# ucítí obrovskou sílu a vystřelí. Energie nedriftuje — exploduje.

# %%
p0, box4 = cubic_lattice(4, 0.8)
v0 = remove_drift(maxwell_velocities(len(p0), 1.0, rng=np.random.default_rng(5)))
ff4 = lambda p: lj_forces(p, box4)

fig, ax = plt.subplots()
for dt_bad, label in [(0.005, "0.005 (fine)"), (0.03, "0.03 (marginal)"), (0.06, "0.06 (blows up)")]:
    _, _, h = run(p0.copy(), v0.copy(), dt_bad, 400, ff4, sample_every=5)
    ax.semilogy(h["step"] * dt_bad, np.abs(h["total"]), label=f"$\\Delta t$ = {label}")
ax.set(xlabel="time", ylabel="|total energy|", title="Past the stability limit, energy detonates")
ax.legend()
plt.show()

# %% [markdown]
# Všimni si, že osa y je logaritmická. Je to tentýž geometrický růst jako porušení CFL podmínky
# v `01_math_toolkit` §7 — mechanismus je jiný, podpis identický.

# %% [markdown]
# ### 7b. Zapomenutá konvence nejbližšího obrazu
#
# Vynech člen s `round` a částice u protilehlých stěn se přestanou vidět jako sousedé. Krabice
# přestane být periodická a potichu se z ní stane krabice s tvrdými, neviditelnými stěnami —
# síly jsou prostě špatně, bez jediné chybové hlášky.

# %%
def lj_forces_no_mic(pos, box, rcut=2.5):
    """Deliberately broken: no minimum image."""
    dr = pos[:, None, :] - pos[None, :, :]
    r2 = np.einsum("ijk,ijk->ij", dr, dr)
    np.fill_diagonal(r2, np.inf)
    inside = r2 < rcut * rcut
    inv2 = np.where(inside, 1.0 / r2, 0.0)
    inv6 = inv2 ** 3
    coef = 24.0 * inv2 * inv6 * (2.0 * inv6 - 1.0)
    return np.einsum("ij,ijk->ik", coef, dr), 0.0


p, bx = cubic_lattice(4, 0.8)
p = p + 0.05 * np.random.default_rng(1).standard_normal(p.shape)
f_ok, _ = lj_forces(p, bx)
f_bad, _ = lj_forces_no_mic(p, bx)

worst = np.abs(f_ok - f_bad).sum(axis=1).argmax()
print(f"particle {worst}:")
print(f"  correct force : {f_ok[worst]}")
print(f"  without MIC   : {f_bad[worst]}")
print(f"\nparticles with a materially wrong force: "
      f"{int((np.abs(f_ok - f_bad).max(axis=1) > 1e-6).sum())} of {len(p)}")
print(f"net force on the system, correct : {np.abs(f_ok.sum(axis=0)).max():.2e}  (must be ~0)")
print(f"net force on the system, broken  : {np.abs(f_bad.sum(axis=0)).max():.2e}")

# %% [markdown]
# Newtonův třetí zákon zaručuje, že výslednice sil na izolovaný systém je nula. Pořád je —
# protože ta chyba je symetrická, a právě proto tahle přežije letmé testování. I průběh energie
# vypadá věrohodně. Jediné, co je špatně, je fyzika: systém má povrchy, které mít nemá.

# %% [markdown]
# ### 7c. Ořezání bez posunutí
#
# Dvojice přecházející přes $r_c$ skočí o $U(r_c) = -0{,}0163$. Každá taková událost vnese
# energii. Při pár stech částicích, které přecházejí neustále, celek soustavně stoupá.

# %%
r = np.linspace(0.95, 3.2, 500)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))

axes[0].plot(r, lj_potential(r, shift=False), label="truncated, not shifted")
axes[0].plot(r, lj_potential(r, shift=True), label="truncated and shifted")
axes[0].axvline(2.5, color="grey", ls=":", lw=1)
axes[0].set(xlabel="$r$", ylabel="$U(r)$", ylim=(-1.2, 1.0),
            title="The step at $r_c$ is small but relentless")
axes[0].legend(fontsize=8)

p0, box5 = cubic_lattice(4, 0.85)
v0 = remove_drift(maxwell_velocities(len(p0), 1.2, rng=np.random.default_rng(9)))
for shift_on, label in [(True, "shifted"), (False, "not shifted")]:
    ff5 = lambda p, s=shift_on: lj_forces(p, box5, shift=s)
    _, _, h = run(p0.copy(), v0.copy(), 0.004, 4000, ff5, sample_every=20)
    axes[1].plot(h["step"] * 0.004, (h["total"] - h["total"][0]) / abs(h["total"][0]), label=label)
axes[1].set(xlabel="time", ylabel="$(E - E_0)/|E_0|$", title="Unshifted cutoff leaks energy")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# Posunutí opraví energii, ale ne sílu, která má v $r_c$ pořád nespojitost. Pro většinu účelů
# je to snesitelné; kde není, je obvyklou odpovědí hladká přepínací funkce, která obojí na
# posledním půl sigma plynule stáhne k nule.

# %% [markdown]
# ## 8. Cena a srovnání
#
# Smyčka přes všechny dvojice je $\mathcal{O}(N^2)$: každá částice proti každé jiné. To je
# dominantní cena jakéhokoli MD kroku — samotný integrátor je $\mathcal{O}(N)$ a prakticky
# zadarmo.

# %%
sizes, times = [], []
for n_side_c in (4, 5, 6, 7, 8, 9, 10, 11):
    p, b = cubic_lattice(n_side_c, 0.8)
    reps = 10 if len(p) < 400 else 3
    t0 = time.perf_counter()
    for _ in range(reps):
        lj_forces(p, b)
    sizes.append(len(p))
    times.append((time.perf_counter() - t0) / reps)

sizes, times = np.array(sizes), np.array(times)
# fit only the larger sizes: below a few hundred particles, numpy call overhead dominates
big = sizes >= 200
print(f"measured scaling exponent (N >= 200): {observed_order(sizes[big], times[big]):.2f}   (expect ~2)")

fig, ax = plt.subplots()
ax.loglog(sizes, times, "o-", label="measured")
ref = times[big][0] * (sizes / sizes[big][0]) ** 2
ax.loglog(sizes, ref, "k--", lw=1, label="$\\mathcal{O}(N^2)$")
ax.set(xlabel="number of particles $N$", ylabel="seconds per force evaluation",
       title="All-pairs cost")
ax.legend()
plt.show()

# %% [markdown]
# **Kdy je $\mathcal{O}(N^2)$ špatná odpověď.**
#
# | Přístup | Cena | Použij, když |
# |---|---|---|
# | Všechny dvojice (tenhle sešit) | $\mathcal{O}(N^2)$ | $N \lesssim 10^3$, nebo potenciál nemá cutoff |
# | Buňkové / Verletovy seznamy | $\mathcal{O}(N)$ | krátkodosahový potenciál, velké $N$ — standardní produkční volba |
# | Barnes-Hut strom (`11`) | $\mathcal{O}(N \log N)$ | dlouhodosahové síly $1/r$, kde cutoff není legitimní |
# | Particle-in-Cell (`11`) | $\mathcal{O}(N + M \log M)$ | plazma: pole na síti, částice hnané poli |
#
# Klíčové rozlišení je **dosah**. Lennard-Jones klesá jako $r^{-6}$, takže ořezání na
# $2{,}5\sigma$ je obhajitelné a buňkové seznamy dají lineární škálování. Gravitace a Coulombova
# síla klesají jako $r^{-1}$: počet sousedů uvnitř poloměru $r$ roste jako $r^3$, takže vzdálené
# částice přispívají stejně jako blízké a cutoff je prostě špatně. Přesně proto stromové kódy
# existují — viz sešit `11`.
#
# Poznámka ke konstantám: C++ verze téhle smyčky v `cpp/lj_md.cpp` je zhruba 100× rychlejší než
# naivní trojitá smyčka v Pythonu a zhruba srovnatelná s vektorizovaným numpy výše. Sešit `04`
# měří všechny tři.

# %% [markdown]
# ## 9. Cvičení
#
# 1. Implementuj buňkový seznam: rozděl krabici na buňky o hraně $\ge r_c$ a kontroluj jen
#    sousední buňky. Zreprodukuj graf škálování z §8 a ukaž, že dostaneš směrnici blízko 1.
#    Při jakém $N$ to začne porážet všechny dvojice a proč je ten přechod tak pozdě?
# 2. Počáteční mřížka je krystal, ne kapalina. Změř, jak dlouho trvá tání: vynes střední
#    kvadratický posuv proti času a najdi, kde přestane být plochý.
# 3. Nahraď Lennard-Jonese čistě odpudivým WCA potenciálem (LJ ořezaný v minimu $2^{1/6}\sigma$
#    a posunutý nahoru o $\varepsilon$). Zkondenzuje systém pořád do kapaliny? Co ti to říká
#    o tom, který člen řídí fázové chování?
# 4. Velocity Verlet je v přesné aritmetice časově reverzibilní. Proběhni 1000 kroků dopředu,
#    otoč znaménka všech rychlostí, proběhni dalších 1000 a změř, jak blízko se dostaneš
#    k výchozímu stavu. Pak to zopakuj s dvakrát větším $\Delta t$. Co vlastně ten návrat
#    omezuje?
#
# ## 10. Reference
#
# - Scherer, *Computational Physics*, 3. vyd. — §13.11 (Verletovy metody, včetně odvození přes
#   Liouvillův operátor a hromadění chyby), §16.1 (simulace Lennard-Jonesovy tekutiny),
#   §15.2 (silová pole).
# - Stickler & Schachinger, *Basic Concepts in Computational Physics*, 2. vyd. — kapitola
#   o molekulární dynamice, kvůli zasazení do statistické fyziky.
# - Klimo, *Počítačová fyzika 1*, přednáška 2 (`refs/2025/lekce2.pptx`) — inicializace,
#   výpočetní smyčka, výpočet sil.
# - `refs/Literatura/MD1final.pdf`, `MD2final.pdf` a *Molecular Simulations: Fundamentals and
#   Practice* — vlastní MD materiály k předmětu.
# - Referenční implementace: `refs/2025/Priklady/LJMD.ipynb`, `Verlet.ipynb`.
