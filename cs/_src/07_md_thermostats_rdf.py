# %% [markdown]
# # 07 — Molekulární dynamika II: termostaty a struktura
#
# **K čemu metoda je.** Sešit `06` postavil MD kód, který zachovává energii — mikrokanonický
# (NVE) soubor. Skutečné experimenty takové nejsou: sedí při nějaké teplotě a vyměňují energii
# s okolím. Tenhle sešit dělá dvě věci. Přidá **termostat**, aby simulace vzorkovala kanonický
# (NVT) soubor při teplotě, kterou si zvolíš. A vytáhne **radiální distribuční funkci** $g(r)$,
# což je způsob, jak ze samotných souřadnic zjistíš, co ta látka vlastně *je* — plyn, kapalina
# nebo pevná látka.
#
# Tyhle dvě půlky patří k sobě, protože $g(r)$ je rovnovážná střední hodnota a rovnovážná
# střední hodnota má smysl teprve tehdy, když řekneš, přes který soubor průměruješ.
#
# **Předpoklady:** `06_md_potentials_verlet` (celá mašinerie),
# `02_mechanics_statphys` §4, §6 (teplota, NVE vs NVT).
# **Dál:** `09_metropolis_markov` spočítá tutéž $g(r)$ vzorkováním místo integrování — a vyjde
# mu totéž.

# %%
import numpy as np
import matplotlib.pyplot as plt

from cfphys.md import (andersen, berendsen, coordination_number, cubic_lattice, lj_forces,
                       maxwell_velocities, pair_distances, radial_distribution, remove_drift,
                       rescale, run, temperature)
from cfphys.util import use_style

use_style()
rng = np.random.default_rng(7)

# %% [markdown]
# ## 2. Teorie
#
# ### Proč ti obyčejná MD teplotu dát nemůže
#
# Newtonovy rovnice zachovávají energii. Dej jim počáteční stav a celková energie je navždy
# pevná; teplota je pak to, co z ní udělá ekvipartice, a driftuje, jak se energie přelévá mezi
# kinetickou a potenciální. V `06` §5 byl systém nastartován na $T = 1{,}4$ a usadil se na
# $T \approx 1{,}16$, jakmile mřížka roztála. O teplotu si *říct* nemůžeš — můžeš ji jen
# objevit.
#
# Termostat mění pohybové rovnice tak, aby systém vyměňoval energii s pomyslnou lázní, a
# stacionární rozdělení se stane kanonickým:
#
# $$P(\mathbf{r}, \mathbf{v}) \propto \exp\left(-\frac{E(\mathbf{r}, \mathbf{v})}{k_B T}\right)$$
#
# ### Tři termostaty a které z nich lžou
#
# | Termostat | Mechanismus | Vzorkuje NVT? |
# |---|---|---|
# | **Přeškálování rychlostí** | vynásob všechny $\mathbf{v}$ tak, aby bylo $T$ přesně cílové | **ne** |
# | **Berendsen** | totéž, ale uvolněně s časovou konstantou $\tau$ | **ne** |
# | **Andersen** | náhodně nahrazuj jednotlivé rychlosti z Maxwella-Boltzmanna | **ano** |
# | **Nosé-Hoover** | rozšiř hamiltonián o třecí proměnnou | ano (obvykle) |
#
# První dva nejsou jen přibližné — jsou *strukturně* špatně, a to způsobem, který stojí za
# pochopení. Kanonický soubor říká, že systém při teplotě $T$ má fluktuující kinetickou
# energii, s
#
# $$\frac{\sigma_T}{\langle T \rangle} = \sqrt{\frac{2}{3N}}$$
#
# Tvrdé přeškálování nastaví $\sigma_T = 0$ přesně. Vyrobí správnou *střední hodnotu* a špatné
# *rozdělení*. A protože fluktuace jsou termodynamické odezvové funkce (`02` §4 z nich vytáhl
# tepelnou kapacitu), termostat, který fluktuace zničí, zničí zrovna tu fyziku, kterou jsi
# nejspíš chtěl měřit. §7 to ukazuje přímo.
#
# Andersenův termostat funguje, protože to vůbec není úprava dynamiky: je to Monte Carlo tah
# proložený mezi kroky dynamiky. Každá částice s pravděpodobností $\nu\,\Delta t$ za krok
# dostane čerstvou rychlost z Maxwella-Boltzmanna při $T$ — fyzikálně do ní ťukla molekula
# z lázně. Výsledný Markovův řetězec má kanonické rozdělení jako stacionární, přesně. Cenou je,
# že znáhodňuje hybnosti, takže jakýkoli transportní koeficient (difúze, viskozita) naměřený
# pod ním je špatně.
#
# ### Radiální distribuční funkce
#
# $g(r)$ odpovídá na otázku: *když mám částici, o kolik víc je dalších částic ve vzdálenosti
# $r$, než kdyby ta látka byla ideální plyn téže hustoty?*
#
# $$g(r) = \frac{\langle n(r) \rangle}{4\pi r^2 \,\Delta r\, \rho}$$
#
# Jmenovatel je očekávání ideálního plynu — objem kulové slupky krát početní hustota. Právě
# dělení jím dělá z $g(r)$ tvrzení o *struktuře* místo o tom, kolik toho tam je.
#
# Jak $g(r)$ číst:
#
# | Rys | Znamená |
# |---|---|
# | $g(r) = 0$ pro malá $r$ | vyloučený objem — částice se nemohou překrývat |
# | ostrý první vrchol poblíž $2^{1/6}\sigma$ | první koordinační slupka |
# | oscilace klesající k 1 | **kapalina**: lokální uspořádání, žádné dalekodosahové |
# | ostré vrcholy přetrvávající do velkých $r$ | **pevná látka**: dalekodosahové uspořádání |
# | $g(r) \approx 1$ všude za jádrem | **plyn** |
# | $g(r) \to 1$ pro $r \to \infty$ | vždycky — tohle je kontrola tvojí normalizace |
#
# Ten poslední řádek je test správnosti zadarmo. Jestli ti $g(r)$ nejde k jedničce, máš špatně
# normalizaci a nic dalšího, co z ní spočítáš, nebude správně.
#
# $g(r)$ má význam i za hranicí klasifikace: je měřitelná. Rentgenový a neutronový rozptyl dají
# strukturní faktor $S(k)$ a $S(k)$ je Fourierova transformace $g(r)$. Tohle je místo, kde se
# simulace dotkne experimentu.

# %% [markdown]
# ## 3. Jádro algoritmů
#
# Obojí je krátké. Z `cfphys/md/thermostat.py` a `cfphys/md/rdf.py`:

# %%
def andersen_inline(t_target, nu, rng):
    """Each particle has probability nu*dt per step of being hit by the bath."""
    def apply(vel, dt):
        hit = rng.random(len(vel)) < nu * dt
        if hit.any():
            vel = vel.copy()
            vel[hit] = rng.normal(0.0, np.sqrt(t_target), size=(int(hit.sum()), vel.shape[1]))
        return vel
    return apply


def radial_distribution_inline(frames, box, n_bins=200):
    """g(r) over a set of configurations, normalised against the ideal gas."""
    n_part = len(frames[0])
    r_max = 0.5 * box                      # minimum image is only valid below box/2
    edges = np.linspace(0.0, r_max, n_bins + 1)

    counts = np.zeros(n_bins)
    for pos in frames:
        r = pair_distances(pos, box)       # every unique pair, minimum image applied
        counts += np.histogram(r[r < r_max], bins=edges)[0]

    rho = n_part / box**3
    shell = 4.0 / 3.0 * np.pi * (edges[1:]**3 - edges[:-1]**3)
    ideal = 0.5 * n_part * rho * shell * len(frames)     # 0.5: pairs counted once
    return 0.5 * (edges[1:] + edges[:-1]), counts / ideal


print("thermostat and g(r) defined")

# %% [markdown]
# ## 4. Minimální příklad: termostatovaná kapalina
#
# 216 částic při $\rho = 0{,}8$, držených na $T = 1{,}2$ Andersenovým termostatem, s konfiguracemi
# sbíranými po cestě.

# %%
def simulate(density, t_target, n_side=6, steps=12000, nu=1.0, dt=0.004,
             equilibrate=4000, seed=0, thermostat_kind="andersen"):
    """Run thermostatted MD and return (box, frames, temperatures)."""
    local_rng = np.random.default_rng(seed)
    pos, box = cubic_lattice(n_side, density)
    vel = remove_drift(maxwell_velocities(len(pos), t_target, rng=local_rng))
    force_fn = lambda p: lj_forces(p, box)

    thermo = {"andersen": andersen(t_target, nu, rng=local_rng),
              "berendsen": berendsen(t_target, tau=0.1),
              "rescale": (lambda v, dt_: rescale(v, t_target)),
              "none": None}[thermostat_kind]

    frames, temps = [], []

    def collect(step, p, v):
        if step >= equilibrate:
            frames.append(p.copy())
            temps.append(temperature(v))

    pos, vel, _ = run(pos, vel, dt, steps, force_fn, sample_every=50,
                      callback=collect, thermostat=thermo)
    return box, frames, np.array(temps)


box, frames, temps = simulate(0.8, 1.2, seed=1)
r, g = radial_distribution(frames, box)

print(f"N = {len(frames[0])}, box = {box:.3f}, frames kept = {len(frames)}")
print(f"target temperature  : 1.200")
print(f"measured mean       : {temps.mean():.4f}  +/- {temps.std():.4f}")
print(f"\ng(r) tail (r > 2.5) : {g[r > 2.5].mean():.4f}   <- must be ~1, or the normalisation is wrong")

# %% [markdown]
# Termostat drží střední hodnotu tam, kde jsme chtěli, a ocas $g(r)$ sedí na jedničce, aniž by
# mu to někdo nařídil. Obojí jsou kontroly, ne výsledky.

# %% [markdown]
# ## 5. Chování: tři fáze, jedna funkce
#
# Tentýž kód ve třech stavových bodech. Nemění se nic než hustota a teplota.

# %%
states = [(0.05, 1.5, "gas"), (0.80, 1.2, "liquid"), (1.15, 0.45, "solid (dense, cold)")]

fig, ax = plt.subplots(figsize=(9, 4.5))
summary = []
for (dens, t_target, label), colour in zip(states, ("C0", "C1", "C2")):
    box_s, frames_s, temps_s = simulate(dens, t_target, seed=3)
    r_s, g_s = radial_distribution(frames_s, box_s)
    ax.plot(r_s, g_s, color=colour, label=f"{label}:  $\\rho$ = {dens}, $T$ = {t_target}")
    first_peak = r_s[np.argmax(g_s)]
    n_neighbours = coordination_number(r_s, g_s, dens, 1.55)
    summary.append((label, dens, g_s.max(), first_peak, n_neighbours, g_s[r_s > 0.4 * box_s].mean()))

ax.axhline(1.0, color="k", lw=0.7, ls=":")
ax.axvline(2 ** (1 / 6), color="grey", lw=0.8, ls="--")
ax.text(2 ** (1 / 6) + 0.04, 3.4, "$2^{1/6}\\sigma$", fontsize=8, color="grey")
ax.set(xlabel="$r$", ylabel="$g(r)$", xlim=(0, 4.5), title="Gas, liquid and solid tell themselves apart")
ax.legend(fontsize=8)
plt.show()

print(f"{'phase':<22}{'rho':>6}{'peak g':>9}{'at r':>7}{'neighbours':>12}{'tail':>7}")
for label, dens, peak, at_r, n_nb, tail in summary:
    print(f"{label:<22}{dens:>6.2f}{peak:>9.2f}{at_r:>7.2f}{n_nb:>12.1f}{tail:>7.3f}")

# %% [markdown]
# Všechno v té tabulce je fyzika přečtená přímo ze souřadnic:
#
# - **Plyn** je skoro bez struktury — $g \approx 1$ za vyloučeným jádrem, protože při
#   $\rho = 0{,}05$ se částice potkávají zřídka.
# - **Kapalina** má silnou první slupku poblíž $2^{1/6}\sigma$ (minimum párového potenciálu),
#   slabší druhou slupku a pak nic. Lokální uspořádání, žádné dalekodosahové — a *to* je
#   definice kapaliny.
# - **Pevná látka** má ostré, přetrvávající vrcholy: struktura mřížky přežije až k okraji
#   krabice.
#
# Koordinační číslo — integrál $4\pi\rho\int_0^{r_c} r^2 g(r)\,\mathrm{d}r$ do $r_c = 1{,}55$ —
# počítá nejbližší sousedy: pod jedničkou pro řídký plyn, asi dvanáct pro kapalinu a skoro
# patnáct pro pevnou látku. Dvanáct je číslo nejtěsnějšího uspořádání, a že u něj leží
# *kapalina*, je ta podstatná věc: kapaliny si drží v podstatě stejné lokální balení jako
# pevná látka, ze které roztály, a vzdají se jen dalekodosahového uspořádání. U pevné látky je
# číslo vyšší, protože při $\rho = 1{,}15$ je mřížka stlačená natolik, že tenhle cutoff sahá do
# druhé slupky.

# %% [markdown]
# ## 6. Konvergence: kolik vzorkování stačí?
#
# $g(r)$ je střední hodnota, takže konverguje jako střední hodnota — šum klesá jako
# $1/\sqrt{\text{snímky}}$. Nejlevnější způsob, jak zjistit, jestli jsi navzorkoval dost, je
# sledovat veličinu, jejíž odpověď znáš: ocas, který musí být 1.

# %%
box_c, frames_c, _ = simulate(0.8, 1.2, steps=20000, seed=11)

counts = [2, 5, 20, 80, len(frames_c)]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for n_frames in counts:
    r_c, g_c = radial_distribution(frames_c[:n_frames], box_c)
    axes[0].plot(r_c, g_c, lw=1.0, label=f"{n_frames} frames")
axes[0].axhline(1.0, color="k", ls=":", lw=0.8)
axes[0].set(xlabel="$r$", ylabel="$g(r)$", xlim=(0.8, 3.2), ylim=(0, 3.2),
            title="More frames, less noise")
axes[0].legend(fontsize=8)

reference = radial_distribution(frames_c, box_c)[1]
ns = np.array([2, 4, 8, 16, 32, 64, 128])
errs = np.array([np.abs(radial_distribution(frames_c[:n], box_c)[1] - reference).mean()
                 for n in ns])
axes[1].loglog(ns, errs, "o-", label="measured")
axes[1].loglog(ns, errs[0] * np.sqrt(ns[0] / ns), "k--", lw=1,
               label="$1/\\sqrt{\\mathrm{frames}}$")
axes[1].set(xlabel="frames averaged", ylabel="mean $|g - g_{\\mathrm{ref}}|$",
            title="Statistical convergence")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

for n_frames in counts:
    r_c, g_c = radial_distribution(frames_c[:n_frames], box_c)
    print(f"{n_frames:>5} frames:  tail = {g_c[r_c > 2.5].mean():.4f}")

# %% [markdown]
# Chyba klesá jako $1/\sqrt{N_{\text{snímků}}}$, přesně jako u každé Monte Carlo střední
# hodnoty — což je stejně tak varování jako uklidnění. Zmenšit šum na polovinu stojí čtyřikrát
# delší simulaci. Obejít to nejde jinak než snížením rozptylu na snímek, a k tomu je importance
# sampling (`08`) a lepší estimátory.
#
# Jemnost: po sobě jdoucí snímky jsou **korelované**, takže to nejsou nezávislé vzorky a
# efektivní počet je menší než ten nominální. Vzorkování po 50 krocích místo po každém, jako
# tady, je pokus o dekorelaci; udělat to pořádně znamená změřit autokorelační čas.

# %% [markdown]
# ## 7. Způsoby selhání
#
# ### 7a. Termostat, kterému vyjde správná střední hodnota a špatná fyzika
#
# Porovnej rozdělení okamžité teploty pod třemi termostaty s tím, co požaduje kanonický soubor.

# %%
n_part = 216
expected = 1.2 * np.sqrt(2 / (3 * n_part))          # canonical width
span = (1.2 - 5 * expected, 1.2 + 5 * expected)     # a common range, so they are comparable

fig, ax = plt.subplots()
rows = []
for kind, colour in (("rescale", "C3"), ("berendsen", "C1"), ("andersen", "C0")):
    _, _, temps_k = simulate(0.8, 1.2, steps=20000, seed=5, thermostat_kind=kind)
    ax.hist(temps_k, bins=40, range=span, density=True, alpha=0.5, color=colour, label=kind)
    rows.append((kind, temps_k.mean(), temps_k.std()))

ax.axvline(1.2, color="k", lw=1, ls=":")
ax.set(xlabel="instantaneous temperature", ylabel="density",
       title="All three hit the target mean; only one has the right spread")
ax.legend(fontsize=8)
plt.show()

print(f"{'thermostat':<12}{'mean T':>10}{'std T':>10}{'canonical std':>16}")
for kind, mean_t, std_t in rows:
    print(f"{kind:<12}{mean_t:>10.4f}{std_t:>10.5f}{expected:>16.5f}")
print(f"\ncanonical prediction: T * sqrt(2/3N) = {expected:.5f}")

# %% [markdown]
# Tvrdé přeškálování vyrobí *deltafunkci*: teplota je přesně 1,2 v každém jediném kroku, s
# nulovým rozptylem. Berendsen je lepší, ale pořád mnohem užší. Jenom Andersen reprodukuje
# kanonickou šířku.
#
# Kdybys použil přeškálování a pak z fluktuací zkusil vytáhnout tepelnou kapacitu, jako to
# dělal `02` §4, vyšlo by ti nekonečno. Střední hodnota byla celou dobu správně.
#
# ### 7b. Počítání $g(r)$ za polovinu krabice
#
# Konvence nejbližšího obrazu nahrazuje každou částici její nejbližší periodickou kopií. Za
# $r = L/2$ to není dobře definovaný pojem — částice by byla uvnitř cutoff koule dvou různých
# obrazů téhož souseda — takže histogram přestane počítat to, co si myslíš.

# %%
def rdf_overreach(frames, box, n_bins=200, r_max_factor=0.87):
    """Deliberately broken: histogram out to r_max_factor * box instead of box / 2."""
    n_part = len(frames[0])
    edges = np.linspace(0.0, r_max_factor * box, n_bins + 1)
    counts = np.zeros(n_bins)
    for pos in frames:
        counts += np.histogram(pair_distances(pos, box), bins=edges)[0]
    rho = n_part / box**3
    shell = 4.0 / 3.0 * np.pi * (edges[1:]**3 - edges[:-1]**3)
    return 0.5 * (edges[1:] + edges[:-1]), counts / (0.5 * n_part * rho * shell * len(frames))


r_bad, g_bad = rdf_overreach(frames, box)
r_ok, g_ok = radial_distribution(frames, box)

fig, ax = plt.subplots()
ax.plot(r_bad, g_bad, color="C3", lw=1.0, label="histogrammed out to $0.87\\,L$")
ax.plot(r_ok, g_ok, color="C0", lw=1.4, label="correct, stops at $L/2$")
ax.axvline(0.5 * box, color="k", ls="--", lw=1)
ax.text(0.5 * box + 0.05, 2.6, "$L/2$", fontsize=9)
ax.axhline(1.0, color="k", ls=":", lw=0.7)
ax.set(xlabel="$r$", ylabel="$g(r)$", ylim=(0, 3.0),
       title="Past $L/2$ the minimum image convention stops meaning anything")
ax.legend(fontsize=8)
plt.show()

beyond = r_bad > 0.5 * box
print(f"g(r) mean just below L/2 : {g_bad[(r_bad > 2.5) & (r_bad < 0.5 * box)].mean():.4f}")
print(f"g(r) mean beyond L/2     : {g_bad[beyond].mean():.4f}   <- physically meaningless")

# %% [markdown]
# Křivka za $L/2$ klesá k nule — ne proto, že by látka řídla, ale protože se kulová slupka
# poloměru $r$ už nevejde do krychle, takže normalizace předpokládá objem, který simulace
# neobsahuje. Kdo ten artefakt nezná, přečte si to jako skutečný strukturní rys.
#
# **Praktický limit:** $g(r)$ je dostupná jen do $L/2$. Chtít ji dál znamená větší krabici a
# krabice musí růst s třetí mocninou dosahu, který chceš.
#
# ### 7c. Vzorkování před rovnováhou
#
# Simulace začíná na krystalové mřížce. Když začneš sbírat hned, průměruješ tání dohromady
# s kapalinou.

# %%
pos_e, box_e = cubic_lattice(6, 0.8)
vel_e = remove_drift(maxwell_velocities(len(pos_e), 1.2, rng=np.random.default_rng(21)))
early, late = [], []


def split_collect(step, p, v):
    (early if step < 1500 else late).append(p.copy())


run(pos_e, vel_e, 0.004, 14000, lambda p: lj_forces(p, box_e), sample_every=50,
    callback=split_collect, thermostat=andersen(1.2, 1.0, rng=np.random.default_rng(22)))

fig, ax = plt.subplots()
for frames_x, label, colour in ((early, f"first {len(early)} frames (still melting)", "C3"),
                                (late, f"last {len(late)} frames (equilibrated)", "C0")):
    r_x, g_x = radial_distribution(frames_x, box_e)
    ax.plot(r_x, g_x, color=colour, label=label)
ax.axhline(1.0, color="k", ls=":", lw=0.7)
ax.set(xlabel="$r$", ylabel="$g(r)$", xlim=(0, 3.2), title="Averaging the transient in")
ax.legend(fontsize=8)
plt.show()

print(f"first-peak height, un-equilibrated : {radial_distribution(early, box_e)[1].max():.3f}")
print(f"first-peak height, equilibrated    : {radial_distribution(late, box_e)[1].max():.3f}")

# %% [markdown]
# Nezrovnovážený průměr nese zbytkové krystalové uspořádání — strukturu navíc, která
# v rovnováze prostě není. Je to tatáž chyba jako v `05` §7b, kde nevyhození přechodového děje
# vychýlilo Ljapunovův exponent. Je to nejčastější chyba v simulacích vůbec a nikdy se
# neohlásí: výsledkem je vždycky *nějaké* číslo.

# %% [markdown]
# ## 8. Cena a srovnání
#
# $g(r)$ stojí jeden průchod přes všechny dvojice na snímek, takže je to $\mathcal{O}(N^2)$ na
# snímek navrch k výpočtu sil — který je taky $\mathcal{O}(N^2)$. V praxi je to skoro zadarmo,
# protože vzorkuješ po 50–100 krocích, ne po každém.
#
# | Přístup | Co dostaneš | Cena |
# |---|---|---|
# | MD + termostat (tady) | $g(r)$ **a** dynamiku: difúzi, viskozitu, časové korelace | jeden výpočet sil na krok |
# | Metropolisovo MC (`09`) | $g(r)$ a všechny statické rovnovážné střední hodnoty; žádnou dynamiku | jednu *párovou* energii na zkušební tah — na tah mnohem levnější |
# | Rozptylový experiment | $S(k)$, Fourierovu transformaci $g(r)$ | synchrotron |
#
# Skutečná volba mezi MD a Monte Carlem není o rychlosti. Je o tom, že **MD ti dá čas**. Chceš
# difúzní koeficient? Potřebuješ trajektorie a Monte Carlo žádné nemá. Chceš jen statické
# střední hodnoty — $g(r)$, energii, tlak, fázové chování — pak je Monte Carlo obvykle lepší
# nástroj a umí tahy, jaké by žádná fyzikální dynamika neudělala.
#
# Sešit `09` spočítá $g(r)$ pro tentýž systém Metropolisovým vzorkováním. Měly by se shodovat,
# a ta shoda je zviditelněná ergodická hypotéza.

# %% [markdown]
# ## 9. Cvičení
#
# 1. Andersenův termostat má srážkovou frekvenci $\nu$. Změř koeficient vlastní difúze ze
#    středního kvadratického posuvu při $\nu = 0{,}1; 1; 10$ a ukaž, že s rostoucím $\nu$ klesá.
#    Při jakém $\nu$ začne termostat měnit výsledek o víc než je jeho statistická chyba?
# 2. Implementuj Nosé-Hooverův termostat (jedna třecí proměnná $\xi$ s
#    $\dot\xi = (T_{\text{okamžité}}/T - 1)/\tau^2$ a $\dot{\mathbf{v}} = \mathbf{F} - \xi\mathbf{v}$).
#    Reprodukuje kanonické rozdělení teploty z §7a? Zkus ho na jednom harmonickém oscilátoru a
#    uvidíš ho selhat — to je známý problém neergodicity, kvůli kterému vznikly Nosé-Hooverovy
#    *řetězce*.
# 3. Najdi přechod tání: proskenuj $T$ při $\rho = 1{,}0$ a vynes výšku prvního vrcholu $g(r)$
#    a koordinační číslo proti $T$. Kde mění charakter?
# 4. Spočítej strukturní faktor
#    $S(k) = 1 + 4\pi\rho\int_0^\infty r^2 \frac{\sin kr}{kr}(g(r)-1)\,\mathrm{d}r$ pro kapalinu.
#    Useknutí na $L/2$ vyrobí v $S(k)$ zvlnění — co to je a co bys s tím dělal?
#
# ## 10. Reference
#
# - Scherer, *Computational Physics*, 3. vyd. — §16.1 (simulace Lennard-Jonesovy tekutiny):
#   §16.1.2 okrajové podmínky a střední tlak, §16.1.3 počáteční podmínky a střední teplota,
#   §16.1.4 analýza výsledků.
# - Frenkel & Smit, *Understanding Molecular Simulation* — §4.4 je zdrojem normalizace $g(r)$
#   použité tady a kap. 6 pokrývá termostaty pořádně.
# - Klimo, *Počítačová fyzika 1*, přednáška 2 (`refs/2025/lekce2.pptx`) — soubory; přednáška 4
#   (`lekce4.pptx`) — NVT Lennard-Jonesova simulace a radiální distribuční funkce.
# - Referenční implementace: `refs/2025/Priklady/Metropolis/radialDistribution.m` a `LJ_NVT.m`,
#   které `radial_distribution` v tomhle sešitu následuje.
# - `refs/Literatura/MD2final.pdf` a *Molecular Simulations: Fundamentals and Practice* —
#   vlastní zpracování souborů a struktury k předmětu.
