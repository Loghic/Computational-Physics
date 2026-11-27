# %% [markdown]
# # 09 — Metropolis, Markovovy řetězce a ergodicita
#
# **K čemu metoda je.** Sešit `08` skončil u zdi. Importance sampling potřebuje návrhovou
# hustotu, ze které umíš losovat *a* vyhodnotit ji, normovanou. Rozdělení, které ve statistické
# fyzice doopravdy chceme, je Boltzmannovo $p(\mathbf{x}) \propto e^{-E(\mathbf{x})/k_BT}$, a
# znormovat ho znamená spočítat partiční funkci $Z$ — $3N$-rozměrný integrál, tedy přesně to,
# co neumíme.
#
# Metropolis tu zeď obejde. Místo losování nezávislých vzorků postav náhodnou procházku, jejíž
# *dlouhodobá četnost návštěv* je to rozdělení, které chceš. Procházka vždy jen porovnává dva
# stavy, takže se $Z$ vykrátí a nikdy ho není potřeba znát. Je to nejdůležitější algoritmus
# výpočetní statistické fyziky.
#
# **Předpoklady:** `08_monte_carlo_sampling` (vzorkování a importance sampling),
# `02_mechanics_statphys` §7 (Boltzmannův faktor), `07_md_thermostats_rdf` ($g(r)$).
# **Odměna:** §8 spočítá $g(r)$ pro tutéž kapalinu jako sešit `07`, vzorkováním místo
# integrováním, a vyjde totéž.

# %%
import numpy as np
import matplotlib.pyplot as plt

from cfphys.mc import (autocorrelation, ising_sweep, lj_energy, lj_energy_one,
                       lj_mc_sweep, metropolis, stationary_distribution)
from cfphys.md import cubic_lattice, radial_distribution
from cfphys.util import use_style

use_style()
rng = np.random.default_rng(99)

# %% [markdown]
# ## 2. Teorie
#
# ### Markovovy řetězce a matice přechodu
#
# **Markovův proces** je takový, který nemá paměť: kam půjdeš dál, závisí jen na tom, kde jsi,
# ne na tom, jak ses tam dostal. Pro konečnou množinu stavů je to **matice přechodu** $T$, kde
# $T_{ij}$ je pravděpodobnost přechodu ze stavu $i$ do $j$. Každý řádek dává v součtu jedničku.
#
# Rozdělení $\boldsymbol{\pi}$ je **stacionární**, pokud ho běh řetězce nemění:
#
# $$\boldsymbol{\pi} T = \boldsymbol{\pi}$$
#
# — takže $\boldsymbol{\pi}$ je levý vlastní vektor $T$ s vlastním číslem 1.
#
# ### Ergodicita: dvě podmínky, obě nutné
#
# Stacionární rozdělení existuje, je jediné a řetězec k němu konverguje z libovolného startu,
# pokud je řetězec
#
# - **ireducibilní** — z každého stavu je dosažitelný každý jiný. Jinak se řetězec zasekne
#   v podmnožině a odpověď závisí na tom, kde jsi začal.
# - **aperiodický** — necykluje s pevnou periodou.
#
# Dohromady je to **ergodicita** a praktickým tvrzením je **ergodická hypotéza**: dlouhý časový
# průměr podél jednoho řetězce se rovná průměru přes soubor. To je povolení nahradit nemožný
# integrál dlouhou simulací, a §8 je jeho proplacení.
#
# ### Detailní rovnováha
#
# Chceme řetězec s předepsaným $\boldsymbol{\pi}$ *sestrojit*. Místo řešení pro $T$ uložíme
# silnější, lokální podmínku **detailní rovnováhy**:
#
# $$\pi_i T_{ij} = \pi_j T_{ji}$$
#
# Slovy: v rovnováze přesně vyvažuje provoz z $i$ do $j$ provoz z $j$ do $i$. Sečtením přes $i$
# dostaneš stacionaritu, takže detailní rovnováha je postačující (ne nutná, ale je
# konstruktivní, a o to jde).
#
# ### Metropolisovo pravidlo
#
# Rozděl každý tah na symetrický návrh a přijímací test. Navrhni $j$ z $i$ s pravděpodobností
# $q_{ij} = q_{ji}$ a pak přijmi s
#
# $$A_{ij} = \min\left(1, \frac{\pi_j}{\pi_i}\right)$$
#
# Ověř detailní rovnováhu: je-li $\pi_j > \pi_i$, pak $A_{ij} = 1$ a $A_{ji} = \pi_i/\pi_j$,
# takže $\pi_i q A_{ij} = \pi_i q$ a $\pi_j q A_{ji} = \pi_j q \pi_i / \pi_j = \pi_i q$. Rovnost.
# Funguje to pro libovolné $\boldsymbol{\pi}$.
#
# **Vystupuje jen ten poměr.** Pro Boltzmannovo rozdělení
#
# $$\frac{\pi_j}{\pi_i} = \frac{e^{-E_j/k_BT}/Z}{e^{-E_i/k_BT}/Z} = e^{-\Delta E/k_BT}$$
#
# a $Z$ je pryč. Tahy dolů se vždycky přijímají; tahy nahoru s pravděpodobností
# $e^{-\Delta E / k_BT}$. Ten jeden řádek je důvod, proč je statistická fyzika spočitatelná.
#
# ### Zlomek přijetí
#
# Velikost kroku je volný parametr a záleží na něm. Příliš malý a každý tah se přijme, ale
# procházka se sotva hne. Příliš velký a skoro každý tah se zamítne, takže se procházka zase
# sotva hne. Obě krajnosti prozkoumávají pomalu; optimum je mezi nimi, konvenčně uváděné jako
# zlomek přijetí kolem **0,2–0,5** (0,234 je asymptoticky optimální hodnota pro Metropolise
# s náhodnou procházkou ve vysokých rozměrech). §6 to změří.

# %% [markdown]
# ## 3. Jádro algoritmu
#
# Z `cfphys/mc/metropolis.py`. Celá metoda jsou ty tři řádky kolem testu
# `np.log(rng.random()) < ...`.

# %%
def metropolis_inline(log_target, x0, n, step, rng, burn_in=0):
    """Random-walk Metropolis. log_target may be unnormalised — only differences are used."""
    x = np.asarray(x0, dtype=float)
    logp = log_target(x)
    out = np.empty((n,) + x.shape)
    accepted = 0
    for i in range(n + burn_in):
        trial = x + rng.normal(0.0, step, size=x.shape)
        logp_trial = log_target(trial)
        if np.log(rng.random()) < logp_trial - logp:        # always true if uphill
            x, logp = trial, logp_trial
            accepted += 1
        if i >= burn_in:
            out[i - burn_in] = x
    return out, accepted / (n + burn_in)


def lj_mc_sweep_inline(pos, box, beta, max_dr, rng):
    """One sweep = N attempted single-particle moves, each costing O(N), not O(N^2)."""
    accepted = 0
    for i in rng.permutation(len(pos)):
        old = pos[i]
        trial = (old + rng.uniform(-max_dr, max_dr, size=pos.shape[1])) % box
        delta = lj_energy_one(pos, i, trial, box) - lj_energy_one(pos, i, old, box)
        if delta <= 0.0 or rng.random() < np.exp(-beta * delta):   # the Metropolis rule
            pos[i] = trial
            accepted += 1
    return pos, accepted / len(pos)


print("metropolis and the Lennard-Jones sweep")

# %% [markdown]
# ## 4. Minimální příklad: vzorkování bez normalizace
#
# Bimodální cíl, napsaný schválně **nenormovaně** — jeho integrál nikdy nepočítáme a nikdy ho
# nepotřebujeme.

# %%
def log_target(x):
    """log of an unnormalised bimodal density."""
    return np.log(np.exp(-((x - 1.2) ** 2) / 0.08)
                  + 0.6 * np.exp(-((x - 2.6) ** 2) / 0.18) + 1e-300)


chain, acceptance = metropolis(log_target, np.array(1.0), 200_000, step=0.6,
                               rng=rng, burn_in=5_000)

grid = np.linspace(-0.5, 4.5, 500)
density = np.exp(log_target(grid))
density /= np.trapezoid(density, grid)          # normalise only for the plot

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].plot(chain[:1500], lw=0.6)
axes[0].set(xlabel="step", ylabel="$x$", title="The chain wanders between the two modes")

axes[1].hist(chain.ravel(), bins=90, range=(-0.5, 4.5), density=True, color="0.75")
axes[1].plot(grid, density, "crimson", lw=1.8, label="target (normalised for display)")
axes[1].set(xlabel="$x$", ylabel="density", title="Visiting frequency = the target")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"acceptance fraction : {acceptance:.3f}")
print(f"chain mean          : {chain.mean():.4f}")
print(f"exact mean          : {np.trapezoid(grid * density, grid):.4f}")

# %% [markdown]
# ## 5. Chování
#
# ### Matice přechodu a její stacionární rozdělení
#
# Tři stavy, vymyšlená matice přechodu. Dva způsoby, jak zjistit, kde řetězec tráví čas: umocni
# $T$ na vysokou mocninu, nebo vezmi vlastní vektor. Shodnou se, a shodne se s nimi i skutečný
# běh řetězce.

# %%
T = np.array([[0.70, 0.20, 0.10],
              [0.15, 0.60, 0.25],
              [0.20, 0.30, 0.50]])

pi_eig = stationary_distribution(T)
pi_power = np.linalg.matrix_power(T, 500)[0]

state, visits = 0, np.zeros(3)
for _ in range(300_000):
    state = rng.choice(3, p=T[state])
    visits[state] += 1
pi_empirical = visits / visits.sum()

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
width = 0.26
idx = np.arange(3)
for offset, (vals, label) in zip((-width, 0, width),
                                 ((pi_eig, "eigenvector"), (pi_power, "$T^{500}$"),
                                  (pi_empirical, "simulated"))):
    axes[0].bar(idx + offset, vals, width, label=label)
axes[0].set(xticks=idx, xticklabels=["A", "B", "C"], ylabel="$\\pi$",
            title="Three routes to the same stationary distribution")
axes[0].legend(fontsize=8)

distances = [np.abs(np.linalg.matrix_power(T, k)[0] - pi_eig).sum() for k in range(1, 40)]
axes[1].semilogy(range(1, 40), distances)
axes[1].set(xlabel="steps $k$", ylabel="$\\|T^k_{0\\cdot} - \\pi\\|_1$",
            title="Forgetting the start, geometrically")
plt.tight_layout()
plt.show()

print(f"eigenvector : {np.round(pi_eig, 5)}")
print(f"T^500       : {np.round(pi_power, 5)}")
print(f"simulated   : {np.round(pi_empirical, 5)}")
print(f"\nsecond eigenvalue |lambda_2| = {sorted(np.abs(np.linalg.eigvals(T)))[-2]:.4f}"
      f"  -> relaxation time {-1 / np.log(sorted(np.abs(np.linalg.eigvals(T)))[-2]):.2f} steps")

# %% [markdown]
# Rychlost zapomínání určuje **druhé** vlastní číslo. $\lambda_1 = 1$ je stacionární stav;
# $|\lambda_2|$ řídí, jak rychle odezní všechno ostatní. Řetězec s $|\lambda_2|$ blízko jedné se
# k rovnováze dostává pomalu — a u fyzikálních systémů níž se přesně tohle děje poblíž fázového
# přechodu.
#
# ### Isingův model
#
# Nejjednodušší systém se skutečným fázovým přechodem. Spiny $s_i = \pm 1$ na čtvercové mřížce,
# energie $E = -\sum_{\langle ij \rangle} s_i s_j$. Pod kritickou teplotou se spiny spontánně
# uspořádají, nad ní ne. Onsager to v roce 1944 vyřešil přesně:
#
# $$T_c = \frac{2}{\ln(1 + \sqrt{2})} \approx 2{,}269$$

# %%
def ising_run(size, temp, sweeps=800, burn=300, seed=0):
    local = np.random.default_rng(seed)
    spins = local.choice([-1, 1], size=(size, size)).astype(np.int64)
    mags, energies, accs = [], [], []
    for sweep in range(sweeps):
        spins, acc = ising_sweep(spins, 1.0 / temp, local)
        if sweep >= burn:
            mags.append(abs(spins.mean()))
            energies.append(-np.sum(spins * (np.roll(spins, 1, 0) + np.roll(spins, 1, 1))) / spins.size)
            accs.append(acc)
    return np.mean(mags), np.mean(energies), np.var(mags) * spins.size / temp**2, np.mean(accs)


temps = np.linspace(1.4, 3.4, 24)
results = np.array([ising_run(16, t, seed=int(100 + i)) for i, t in enumerate(temps)])
t_c = 2.0 / np.log(1 + np.sqrt(2))

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for ax, col, label in zip(axes, (0, 1, 2),
                          ("$\\langle |m| \\rangle$", "energy per spin", "susceptibility")):
    ax.plot(temps, results[:, col], "o-", ms=4)
    ax.axvline(t_c, color="crimson", ls="--", lw=1)
    ax.set(xlabel="$T$", ylabel=label)
axes[0].text(t_c + 0.05, 0.85, "$T_c$", color="crimson")
axes[0].set_title("Order parameter")
axes[1].set_title("Energy")
axes[2].set_title("Fluctuations peak at $T_c$")
plt.tight_layout()
plt.show()

print(f"Onsager T_c                     : {t_c:.4f}")
print(f"T of peak susceptibility (16x16): {temps[np.argmax(results[:, 2])]:.4f}")
print(f"acceptance fraction, T = 1.4    : {results[0, 3]:.3f}")
print(f"acceptance fraction, T = 3.4    : {results[-1, 3]:.3f}")

# %% [markdown]
# Magnetizace klesne z 1 na 0, energie má inflexi a susceptibilita má vrchol — všechno poblíž
# $T_c$. Vrchol je od Onsagerovy hodnoty mírně posunutý, protože mřížka $16 \times 16$ není
# nekonečná; pořádné určení $T_c$ vyžaduje škálování s konečnou velikostí přes několik velikostí
# mřížky.

# %% [markdown]
# ## 6. Konvergence: ladění velikosti kroku
#
# Zlomek přijetí není co maximalizovat. Záleží na tom, jak rychle se řetězec dekoreluje, a to je
# nejhorší v **obou** krajnostech.

# %%
steps = np.array([0.02, 0.05, 0.1, 0.3, 0.6, 1.2, 2.5, 5.0, 10.0])
rows = []
for step in steps:
    chain_s, acc_s = metropolis(log_target, np.array(1.0), 40_000, step=step,
                                rng=np.random.default_rng(4), burn_in=2_000)
    acf = autocorrelation(chain_s.ravel(), max_lag=400)
    tau = 1.0 + 2.0 * np.sum(acf[1:][acf[1:] > 0.02])        # integrated autocorrelation time
    rows.append((step, acc_s, tau, chain_s.mean()))

rows = np.array(rows)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].semilogx(rows[:, 0], rows[:, 1], "o-")
axes[0].axhspan(0.2, 0.5, color="C2", alpha=0.15, label="conventional target 0.2–0.5")
axes[0].set(xlabel="proposal step", ylabel="acceptance fraction", title="Acceptance falls with step size")
axes[0].legend(fontsize=8)

axes[1].loglog(rows[:, 0], rows[:, 2], "o-")
axes[1].set(xlabel="proposal step", ylabel="autocorrelation time $\\tau$",
            title="Cost per independent sample has a minimum")
plt.tight_layout()
plt.show()

print(f"{'step':>7}{'acceptance':>13}{'tau':>9}{'mean':>10}")
for step, acc_s, tau, mean_s in rows:
    print(f"{step:>7.2f}{acc_s:>13.3f}{tau:>9.1f}{mean_s:>10.4f}")
best = rows[np.argmin(rows[:, 2])]
print(f"\nfastest mixing at step {best[0]}, acceptance {best[1]:.2f}, tau {best[2]:.1f}")

# %% [markdown]
# $\tau$ je počet kroků řetězce mezi efektivně nezávislými vzorky, takže užitečný počet vzorků
# je $N/\tau$, ne $N$. Minimum sedí u kroku asi 1,2, kde je zlomek přijetí pár desetin — a odtud
# pochází to pravidlo palce.
#
# Podívej se ale na nejmenší kroky. Při kroku 0,02 je hlášená střední hodnota 1,24 proti
# skutečné 1,86, a při 0,05 je naměřené $\tau$ *větší* než při 0,02. Ani jednomu číslu se nedá
# věřit: ty řetězce během 40 000 kroků nikdy nepřešly mezi oběma módy, takže navzorkovaly jeden
# mód a odhadu autokorelace došla řada dřív než korelace. Příliš malý krok nejenže řetězec
# zpomalí — udělá ho efektivně neergodickým, a o tom je §7a.

# %% [markdown]
# ## 7. Způsoby selhání
#
# ### 7a. Řetězec, který se nedostane všude
#
# Ireducibilita není ozdoba. S cílem, který má dva dobře oddělené módy, a návrhem příliš malým
# na to, aby mezi nimi skákal, řetězec jeden mód navzorkuje dokonale a ohlásí sebevědomou,
# špatnou odpověď.

# %%
def log_bimodal_far(x):
    """Two narrow modes a long way apart."""
    return np.log(np.exp(-((x + 4.0) ** 2) / 0.1) + np.exp(-((x - 4.0) ** 2) / 0.1) + 1e-300)


fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, step, title in ((axes[0], 0.35, "step 0.35: trapped"), (axes[1], 6.0, "step 6.0: ergodic")):
    chain_f, acc_f = metropolis(log_bimodal_far, np.array(-4.0), 120_000, step=step,
                                rng=np.random.default_rng(8), burn_in=2_000)
    ax.hist(chain_f.ravel(), bins=100, range=(-6, 6), density=True, color="0.75")
    ax.set(xlabel="$x$", ylabel="density", title=f"{title}  (acc {acc_f:.2f})")
    frac = float(np.mean(chain_f > 0))
    ax.text(0.03, 0.9, f"fraction in right mode: {frac:.3f}\n(true value 0.500)",
            transform=ax.transAxes, fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="0.7"))
plt.tight_layout()
plt.show()

for step in (0.35, 1.0, 3.0, 6.0):
    chain_f, acc_f = metropolis(log_bimodal_far, np.array(-4.0), 120_000, step=step,
                                rng=np.random.default_rng(8), burn_in=2_000)
    print(f"step {step:>4.2f}:  acceptance {acc_f:.3f},  fraction in right mode "
          f"{float(np.mean(chain_f > 0)):.4f}   (should be 0.5)")

# %% [markdown]
# Při kroku 0,35 je zlomek přijetí zdravých 0,6 — přesně v doporučeném pásmu — a odpověď je
# naprosto špatně. **Zlomek přijetí není diagnostika ergodicity.** Nic na výstupu zaseknutého
# řetězce nevypadá špatně; musíš znát fyziku dost dobře na to, abys to tušil. Přesně tenhle
# problém řeší parallel tempering, umbrella sampling a klastrové algoritmy, a je to důvod, proč
# je Isingův model poblíž $T_c$ (kde domény zvětší) pro Metropolise s převracením jednoho spinu
# těžký.
#
# ### 7b. Zapomenutý burn-in
#
# Řetězec startuje tam, kam ho dáš, což obvykle není typický stav.

# %%
start_far = np.array(12.0)
chain_b, _ = metropolis(log_target, start_far, 60_000, step=1.2,
                        rng=np.random.default_rng(12), burn_in=0)

fig, ax = plt.subplots()
ax.plot(chain_b.ravel()[:4_000], lw=0.7)
ax.axvspan(0, 400, color="C3", alpha=0.2, label="burn-in: not from the target")
ax.set(xlabel="step", ylabel="$x$", title="Starting far from anywhere the target lives")
ax.legend(fontsize=8)
plt.show()

exact_mean = float(np.trapezoid(grid * density, grid))
print(f"exact mean                        : {exact_mean:.4f}")
print(f"mean over all 60,000 steps        : {chain_b.mean():.4f}")
print(f"mean discarding the first 400     : {chain_b[400:].mean():.4f}")
print(f"\nshort run, 2,000 steps, no discard : {chain_b[:2000].mean():.4f}")
print(f"short run, 2,000 steps, discarded  : {chain_b[400:2000].mean():.4f}")

# %% [markdown]
# Vyhození burn-inu zkreslení odstraní, ale všimni si posledních dvou řádků: na krátkém řetězci
# to pomůže a pořád to nestačí, protože 1 600 korelovaných vzorků je zkrátka málo. Burn-in a
# délka běhu jsou oddělené problémy a opravit jeden neopraví druhý.
#
# Tahle chyba se objevuje potřetí — `05` §7b zkreslil Ljapunovův exponent, `07` §7c zkreslil
# $g(r)$ a tady zkresluje střední hodnotu. Přechodové děje nejsou zvláštní případ; jejich
# vyhazování je součást metody.

# %% [markdown]
# ## 8. Odměna: Monte Carlo a molekulární dynamika se shodnou
#
# Sešit `07` spočítal $g(r)$ pro Lennard-Jonesovu kapalinu integrováním Newtonových rovnic
# s termostatem. Tady je tentýž stavový bod — $\rho = 0{,}8$, $T = 1{,}2$ — navzorkovaný
# Metropolisovým Monte Carlem. Žádné síly, žádné rychlosti, žádný čas: jen navrhované posuny
# přijímané nebo zamítané podle $e^{-\Delta E / k_BT}$.
#
# Jestli ergodická hypotéza platí, musí obojí dát totéž.

# %%
density_mc, temp_mc = 0.8, 1.2
pos, box = cubic_lattice(5, density_mc)
beta = 1.0 / temp_mc

frames, accs = [], []
for sweep in range(1400):
    pos, acc = lj_mc_sweep(pos, box, beta, max_dr=0.12, rng=rng)
    accs.append(acc)
    if sweep >= 400 and sweep % 10 == 0:
        frames.append(pos.copy())

r_mc, g_mc = radial_distribution(frames, box)
print(f"N = {len(pos)}, sweeps = 1400, frames kept = {len(frames)}")
print(f"acceptance fraction after equilibration: {np.mean(accs[400:]):.3f}")
print(f"energy per particle: {lj_energy(pos, box) / len(pos):.4f}")

# %%
from cfphys.md import andersen, lj_forces, maxwell_velocities, remove_drift, run

pos_md, box_md = cubic_lattice(5, density_mc)
vel_md = remove_drift(maxwell_velocities(len(pos_md), temp_mc, rng=rng))
md_frames = []
run(pos_md, vel_md, 0.004, 16_000, lambda p: lj_forces(p, box_md), sample_every=50,
    callback=lambda s, p, v: md_frames.append(p.copy()) if s >= 4_000 else None,
    thermostat=andersen(temp_mc, 1.0, rng=rng))
r_md, g_md = radial_distribution(md_frames, box_md)

fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(r_md, g_md, lw=2.4, color="C0", alpha=0.6, label=f"MD + thermostat ({len(md_frames)} frames)")
ax.plot(r_mc, g_mc, lw=1.3, color="C3", label=f"Metropolis MC ({len(frames)} frames)")
ax.axhline(1.0, color="k", ls=":", lw=0.7)
ax.set(xlabel="$r$", ylabel="$g(r)$", xlim=(0.8, 0.5 * box),
       title=f"Same liquid, two unrelated methods ($\\rho$ = {density_mc}, $T$ = {temp_mc})")
ax.legend(fontsize=8)
plt.show()

window = (r_mc > 0.9) & (r_mc < 2.5)
print(f"MC first peak : {g_mc.max():.3f} at r = {r_mc[np.argmax(g_mc)]:.3f}")
print(f"MD first peak : {g_md.max():.3f} at r = {r_md[np.argmax(g_md)]:.3f}")
print(f"max |g_MC - g_MD| over 0.9 < r < 2.5 : {np.abs(g_mc - g_md)[window].max():.3f}")
print(f"rms difference                        : {np.sqrt(np.mean((g_mc - g_md)[window]**2)):.3f}")

# %% [markdown]
# Křivky leží na sobě. Zbývající rozdíl je statistický šum — MC běh má třetinu snímků — ne
# systematický nesouhlas.
#
# Nad tímhle stojí za to se zastavit. Jeden výpočet sledoval Newtonovy zákony v čase; druhý
# dělal náhodné posuny bez dynamiky, bez hybnosti a bez jakéhokoli pojmu času. Vyrábějí tutéž
# strukturu, protože oba vzorkují totéž kanonické rozdělení, a ergodická hypotéza říká, že
# časový průměr podél jedné trajektorie se rovná průměru přes soubor. Je to předpoklad, pro
# realistický systém se nedá dokázat, a tady se kontroluje.
#
# ### Co použít
#
# | | Molekulární dynamika | Metropolisovo Monte Carlo |
# |---|---|---|
# | Cena jedné aktualizace | $\mathcal{O}(N^2)$ na všechny síly | $\mathcal{O}(N)$ na jeden tah jedné částice |
# | Přirozený soubor | NVE; NVT potřebuje termostat | ten, který si napíšeš do přijímacího pravidla |
# | Dá ti čas? | **ano** — difúzi, viskozitu, korelace | ne |
# | Dostupné tahy | jen to, co fyzika dovolí | cokoli, včetně nefyzikálních zkratek |
# | Bojuje s | dlouhými časovými škálami, vzácnými jevy | ergodicitou, když jsou módy oddělené (§7a) |
#
# Rozhodující otázka je, jestli potřebuješ dynamiku. Když ano, je to MD. Když chceš jen statické
# rovnovážné střední hodnoty, je Monte Carlo obvykle levnější a umí tahy, které by žádná
# fyzikální trajektorie neudělala — prohodit identity dvou částic, změnit objem, vložit částici
# odnikud. Právě tahle volnost ho dělá tak účinným na fázové rovnováhy.

# %% [markdown]
# ## 9. Cvičení
#
# 1. Isingův vrchol v §5 je posunutý od Onsagerova $T_c$. Pusť $L = 8, 16, 32$ a pro každé najdi
#    vrchol susceptibility. Nafituj $T_c(L) = T_c(\infty) + aL^{-1/\nu}$ s $\nu = 1$ a podívej
#    se, jak blízko se dostaneš k 2,269.
# 2. Ověř numericky detailní rovnováhu: pro třístavový řetězec z §5 sestroj Metropolisovu matici
#    přechodu pro nějaké $\boldsymbol{\pi}$ a zkontroluj $\pi_i T_{ij} = \pi_j T_{ji}$ pro každou
#    dvojici.
# 3. Implementuj Wolffův klastrový algoritmus pro Isingův model: převracej celé korelované
#    klastry místo jednotlivých spinů. Porovnej autokorelační časy při $T_c$ — zlepšení poblíž
#    kritického bodu by mělo být dramatické. Proč pomáhá přesně tam, kde má převracení jednoho
#    spinu problém?
# 4. Přidej k Lennard-Jonesově simulaci objemové tahy, abys vzorkoval soubor NPT (přijímací
#    pravidlo dostane člen $PV$ a člen $N\ln(V'/V)$). Změř hustotu jako funkci tlaku při
#    $T = 1{,}2$ a najdi koexistenci kapalina-plyn.
#
# ## 10. Reference
#
# - Scherer, *Computational Physics*, 3. vyd. — §9.3.7 (Metropolisův algoritmus), §16.2 (Monte
#   Carlo simulace), §16.2.1 jednorozměrný Isingův model, §16.2.2 dvourozměrný Isingův model.
# - Stickler & Schachinger, *Basic Concepts in Computational Physics*, 2. vyd. — kapitoly
#   o Markovových řetězcích a Metropolisovi.
# - Klimo, *Počítačová fyzika 1*, přednáška 3 (`refs/2025/lekce3.pptx`) — Monte Carlo ve
#   statistické fyzice; přednáška 4 (`lekce4.pptx`) — NVT Lennard-Jonesova simulace.
# - Referenční implementace: `refs/2025/Priklady/Metropolis/` (`LJ_NVT.m`, `LJ_Energy.m`,
#   `LJ_EnergyChange.m`, `radialDistribution.m`) a `refs/2025/Priklady/Ising/` (`ising2.m`,
#   `MonteCarlo.m`), které `lj_mc_sweep` a `ising_sweep` následují.
# - Metropolis, Rosenbluth, Rosenbluth, Teller & Teller, *Equation of state calculations by fast
#   computing machines*, J. Chem. Phys. 21 (1953) 1087 — originál.
# - Onsager, *Crystal statistics I*, Phys. Rev. 65 (1944) 117 — přesné $T_c$.
