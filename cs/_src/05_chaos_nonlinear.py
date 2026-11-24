# %% [markdown]
# # 05 — Chaos: zobrazení, bifurkace, Ljapunovovy exponenty
#
# **K čemu to je.** Deterministický systém, ve kterém není vůbec žádná náhoda, může být přesto
# nepředvídatelný. Ne „složitý" — doopravdy nepředvídatelný, v tom konkrétním smyslu, že
# jakákoli nejistota v počátečním stavu, jakkoli malá, roste exponenciálně, až vyplní celý
# atraktor. Tenhle sešit to dělá kvantitativním, pomocí jednořádkové rovnice, která to zvládne
# nejlevněji.
#
# Pro zbytek sbírky je to důležité způsobem, který se snadno přehlédne: je to důvod, proč je
# trajektorie molekulární dynamiky bezcenná jako *předpověď*, a přitom naprosto platná jako
# *vzorek*. Sešit `06` to mimochodem tvrdil. Tady se to změří.
#
# **Předpoklady:** `02_mechanics_statphys` §2–§3 (fázový prostor, zachování energie),
# `01_math_toolkit` §3 (zaokrouhlovací chyba).
# **Navazuje na to:** `06`/`07` (proč se MD trajektorie rozbíhají a proč to nevadí),
# `09` (ergodicita — předpoklad, že časové střední hodnoty se rovnají souborovým).

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

from cfphys.chaos import (bifurcation, integrate_rk4, logistic, logistic_prime,
                          lorenz_rhs, lyapunov, orbit, shannon_entropy)
from cfphys.util import use_style

use_style()

# %% [markdown]
# ## 2. Teorie
#
# ### Nejjednodušší možný nelineární systém
#
# Logistické zobrazení je populační model: příští rok je populace úměrná letošní (víc rodičů,
# víc potomků) a tomu, kolik zbývá místa (přelidnění zabíjí). Přeškáluj populaci na
# $x \in [0, 1]$ a máš
#
# $$x_{n+1} = r\,x_n(1 - x_n)$$
#
# Jedna proměnná, jeden parametr, jedno násobení. Nemá žádný důvod být komplikované.
#
# ### Pevné body a jejich stabilita
#
# Pevný bod splňuje $x^* = f(x^*)$. Pro logistické zobrazení je to $x^* = 0$ a
# $x^* = 1 - 1/r$. Jestli se na něj orbita usadí, rozhoduje derivace v něm: poruš o $\delta$ a
# po jednom kroku je porucha $f'(x^*)\delta$. Takže
#
# $$|f'(x^*)| < 1 \;\Rightarrow\; \text{stabilní}, \qquad |f'(x^*)| > 1 \;\Rightarrow\; \text{nestabilní}$$
#
# S $f'(x) = r(1 - 2x)$ má nenulový pevný bod $f'(x^*) = 2 - r$, což je stabilní pro
# $1 < r < 3$. Při $r = 3$ to překročí $-1$ a systém se nestane nestabilním — stane se
# *periodickým* a osciluje mezi dvěma hodnotami. To je **bifurkace zdvojení periody**, a pak
# se to stane znovu a znovu, při stále bližších hodnotách $r$, až je při
# $r_\infty \approx 3{,}5699$ perioda nekonečná a pohyb je chaotický.
#
# ### Feigenbaumova konstanta
#
# Rozestupy mezi po sobě jdoucími zdvojeními se zmenšují univerzálním faktorem:
#
# $$\delta = \lim_{n\to\infty}\frac{r_n - r_{n-1}}{r_{n+1} - r_n} = 4{,}669201609\dots$$
#
# „Univerzální" je myšleno doslova. Je to totéž číslo pro *libovolné* zobrazení s hladkým
# kvadratickým maximem — a bylo naměřeno u kapajícího kohoutku, u konvekce v tekutinách a
# u elektronických oscilátorů. §6 ho změří tady.
#
# ### Ljapunovův exponent
#
# Definice chaosu, kterou jde doopravdy spočítat. Rozjeď dvě orbity vzdálené $\delta_0$ a
# sleduj tu mezeru:
#
# $$|\delta_n| \approx |\delta_0|\,e^{\lambda n}, \qquad
# \lambda = \lim_{n\to\infty}\frac{1}{n}\sum_{i=0}^{n-1}\ln\left|f'(x_i)\right|$$
#
# Použitelný je ten tvar se sumou — jedna orbita, druhá trajektorie není potřeba. Znaménko je
# celá odpověď:
#
# | $\lambda$ | Význam |
# |---|---|
# | $< 0$ | blízké orbity se sbíhají — stabilní pevný bod nebo cyklus |
# | $= 0$ | marginální — přesně na bifurkaci |
# | $> 0$ | **chaos** — exponenciální citlivost na počáteční podmínky |
#
# Při $r = 4$ je logistické zobrazení přesně řešitelné a $\lambda = \ln 2$ naprosto přesně. To
# dává tvrdé číslo, proti kterému jde ověřit implementaci, a §6 toho využívá.
#
# ### Entropie jako míra prozkoumání
#
# $\lambda$ říká, jak rychle se ničí informace o počáteční podmínce. Shannonova entropie říká,
# kolik stavového prostoru orbita nakonec obsadí:
#
# $$S = -\sum_i p_i \ln p_i$$
#
# kde $p_i$ je podíl času stráveného v přihrádce $i$. Je to tentýž vzorec jako termální
# entropie v `02` §7 a dělá tutéž práci — počítá, kolik možností je doopravdy ve hře. Cyklus
# periody 4 navštíví přesně 4 přihrádky a dá přesně $S = \ln 4$.

# %% [markdown]
# ## 3. Jádro algoritmu
#
# Obojí má tři řádky. Z `cfphys/chaos/maps.py`:

# %%
def logistic_inline(x, r):
    return r * x * (1.0 - x)


def lyapunov_inline(r, n=20000, discard=1000, x0=0.4):
    """lambda = <ln |f'(x)|> along one orbit. Vectorised over r."""
    r = np.asarray(r, dtype=float)
    x = np.full(r.shape, x0, dtype=float)
    for _ in range(discard):                       # let the orbit reach the attractor
        x = logistic_inline(x, r)
    total = np.zeros(r.shape)
    for _ in range(n):
        x = logistic_inline(x, r)
        total += np.log(np.abs(r * (1.0 - 2.0 * x)) + 1e-300)
    return total / n


print(f"lambda(r=4)   = {float(lyapunov_inline(4.0)):.6f}")
print(f"exact ln 2    = {np.log(2):.6f}")
assert np.isclose(float(lyapunov_inline(4.0)), float(lyapunov(4.0)))
print("\ninline and cfphys implementations agree")

# %% [markdown]
# ## 4. Minimální příklad: čtyři hodnoty $r$
#
# Totéž zobrazení, tentýž počáteční bod, čtyři hodnoty parametru.

# %%
fig, axes = plt.subplots(1, 4, figsize=(13, 2.9), sharey=True)
for ax, r in zip(axes, (2.8, 3.3, 3.5, 3.9)):
    seq = orbit(logistic, 0.4, 60, r)
    ax.plot(seq, ".-", ms=4, lw=0.8)
    lam = float(lyapunov(r))
    ax.set(title=f"$r$ = {r},  $\\lambda$ = {lam:+.3f}", xlabel="$n$", ylim=(0, 1))
axes[0].set_ylabel("$x_n$")
plt.tight_layout()
plt.show()

for r in (2.8, 3.3, 3.5, 3.9):
    tail = orbit(logistic, 0.4, 2000, r, discard=2000)
    print(f"r = {r}:  distinct values in the attractor ~ "
          f"{len(np.unique(np.round(tail, 6))):5d},  lambda = {float(lyapunov(r)):+.4f}")

# %% [markdown]
# Pevný bod, pak perioda 2, pak perioda 4, a pak — při $r = 3{,}9$ — orbita, která se nikdy
# neopakuje, s tisíci různými hodnotami a kladným Ljapunovovým exponentem. Na rovnici se
# nezměnilo nic kromě jednoho čísla.

# %% [markdown]
# ## 5. Bifurkační diagram
#
# Vynes samotný atraktor jako funkci $r$: pro každé $r$ iteruj dost dlouho, aby se to usadilo,
# a pak zaznamenej, kam orbita chodí.

# %%
r_values = np.linspace(2.5, 4.0, 3000)
rs, xs = bifurcation(r_values, n_keep=250, n_discard=800)

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(rs, xs, ",", color="k", alpha=0.25)
ax.set(xlabel="$r$", ylabel="attractor $x$", xlim=(2.5, 4.0), ylim=(0, 1),
       title="The logistic map's route to chaos")
ax.axvline(3.5699456, color="crimson", ls="--", lw=1)
ax.text(3.575, 0.05, "$r_\\infty$", color="crimson")
ax.grid(False)
plt.show()

# %% [markdown]
# Tři věci k povšimnutí, každá z nich někomu zabrala kariéru:
#
# 1. **Kaskáda je soběpodobná.** Přibliž si libovolné rozvětvení a uvidíš celý diagram znovu.
#    To je to, co dělá $\delta$ univerzální.
# 2. **Chaos není stejnorodý.** Uvnitř chaotické oblasti jsou čisté svislé mezery — *periodická
#    okna*. To nejširší, blízko $r = 3{,}83$, je cyklus periody 3; podle Li-Yorkeovy věty
#    perioda 3 implikuje existenci každé jiné periody.
# 3. **Při $r = 4$ to náhle končí.** Za tím orbity utečou do $-\infty$.

# %% [markdown]
# ## 6. Měření konstant
#
# ### Ljapunovův exponent napříč diagramem
#
# Překryj $\lambda(r)$ přes bifurkační strukturu. Všude, kde se diagram rozvětví, se $\lambda$
# dotkne nuly; všude, kde je to chaotické, je $\lambda > 0$; každé periodické okno se projeví
# jako ostrý skok zpátky pod nulu.

# %%
r_fine = np.linspace(2.5, 4.0, 2000)
lam = lyapunov(r_fine, n=6000, discard=1000)

fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                         gridspec_kw={"height_ratios": [2, 1]})
axes[0].plot(rs, xs, ",", color="k", alpha=0.22)
axes[0].set(ylabel="attractor $x$", ylim=(0, 1), title="Attractor and its Lyapunov exponent")
axes[0].grid(False)

axes[1].axhline(0, color="crimson", lw=1)
axes[1].fill_between(r_fine, 0, lam, where=lam > 0, color="C3", alpha=0.45, label="$\\lambda>0$: chaos")
axes[1].fill_between(r_fine, 0, lam, where=lam <= 0, color="C0", alpha=0.45, label="$\\lambda\\leq 0$: periodic")
axes[1].plot(r_fine, lam, "k", lw=0.7)
axes[1].set(xlabel="$r$", ylabel="$\\lambda$", ylim=(-2.2, 1.0), xlim=(2.5, 4.0))
axes[1].legend(fontsize=8, loc="lower left")
plt.tight_layout()
plt.show()

print(f"lambda at r = 4.0 : {float(lyapunov(4.0, n=200000)):.8f}")
print(f"exact ln 2        : {np.log(2):.8f}")

# %% [markdown]
# ### Feigenbaumova $\delta$, naměřená
#
# Najít bifurkační body přímo je nepříjemné, protože tam $\lambda \to 0$ pomalu. Standardní
# trik je hledat místo toho **superstabilní** hodnoty parametru $R_n$ — ty, kde je $x = 1/2$
# (maximum zobrazení, kde $f' = 0$) sám členem cyklu. To jsou izolované kořeny, snadno se
# ohraničí a splňují tentýž zákon škálování.

# %%
def superstable_residual(r, n):
    """f^(2^n)(1/2) - 1/2. Zero exactly at the superstable parameter of period 2^n."""
    x = 0.5
    for _ in range(2 ** n):
        x = logistic(x, r)
    return x - 0.5


R, lo = [], 1.0
for n in range(8):
    grid = np.linspace(lo + 1e-9, 3.5699457, 40000)
    vals = np.array([superstable_residual(r, n) for r in grid])
    crossing = np.nonzero(np.diff(np.sign(vals)))[0]
    if not len(crossing):
        break
    i = crossing[0]
    R.append(brentq(superstable_residual, grid[i], grid[i + 1], args=(n,)))
    lo = R[-1]

R = np.array(R)
gaps = np.diff(R)
ratios = gaps[:-1] / gaps[1:]

print(f"{'period':>8}{'R_n':>16}{'ratio':>12}")
for n, r_n in enumerate(R):
    ratio = f"{ratios[n - 1]:.5f}" if 0 < n <= len(ratios) else ""
    print(f"{2 ** n:>8}{r_n:>16.10f}{ratio:>12}")
print(f"\nmeasured delta -> {ratios[-1]:.5f}")
print(f"Feigenbaum        4.66920161")

# %% [markdown]
# Čtyři správné číslice z osmiřádkového výpočtu. Konvergence je sama geometrická: každé další
# zdvojení koupí zhruba další číslici a limita se blíží z obou stran.

# %% [markdown]
# ## 7. Způsoby selhání — co chaos udělá s tvojí aritmetikou
#
# ### 7a. Zaokrouhlení je počáteční podmínka
#
# Dvě orbity, které se liší jen v posledním bitu `double`u. V nechaotickém systému ten rozdíl
# zůstane v posledním bitu navždy. Tady dosáhne $\mathcal{O}(1)$ asi za 50 iterací.

# %%
r = 3.9
x_a, x_b = 0.4, 0.4 + 1e-16
n_steps = 120
sep = np.empty(n_steps)
for i in range(n_steps):
    x_a, x_b = logistic(x_a, r), logistic(x_b, r)
    sep[i] = abs(x_a - x_b)

lam_r = float(lyapunov(r))
steps = np.arange(n_steps)

fig, ax = plt.subplots()
ax.semilogy(steps, np.maximum(sep, 1e-18), lw=1, label="measured separation")
ax.semilogy(steps, 1e-16 * np.exp(lam_r * steps), "--", color="crimson",
            label=f"$10^{{-16}}e^{{\\lambda n}}$, $\\lambda$ = {lam_r:.3f}")
ax.axhline(1.0, color="grey", ls=":", lw=1)
ax.set(xlabel="iteration $n$", ylabel="$|x_a - x_b|$", ylim=(1e-18, 10),
       title="A one-bit difference, amplified")
ax.legend(fontsize=8)
plt.show()

crossed = int(np.argmax(sep > 0.1))
print(f"initial difference        : 1e-16  (one ulp)")
print(f"iterations to reach 0.1   : {crossed}")
print(f"predicted ln(1e15)/lambda : {np.log(1e15) / lam_r:.0f}")

# %% [markdown]
# Naměřený růst sleduje $e^{\lambda n}$, dokud nenasytí na velikosti atraktoru. A ta předpověď
# funguje: počet iterací, než zmizí veškerá předpovědní síla, je $\ln(1/\delta_0)/\lambda$,
# nic víc.
#
# **Důsledek pro všechno ostatní v téhle sbírce.** Simulace molekulární dynamiky je chaotická
# přesně v tomhle smyslu — pro Lennard-Jonesovu kapalinu je $\lambda > 0$. Po pár tisících
# krocích nemá tvoje trajektorie žádný vztah k té, kterou bys dostal v přesné aritmetice.
# Sešit `06` §6 to říkal; teď je vidět proč.
#
# Co MD zachraňuje, je **stínovací vlastnost** (shadowing): ačkoli spočítaná trajektorie není
# ta, která začíná z *tvojí* počáteční podmínky, zůstává blízko skutečné trajektorie začínající
# z nějaké *blízké* počáteční podmínky. Protože ti bylo jedno, ve kterém konkrétním mikrostavu
# začínáš, platný vzorek ze souboru je všechno, co jsi kdy potřeboval. Proto taky pořád záleží
# na zachovávaných veličinách — zachování energie je vlastnost celé rodiny trajektorií, takže
# zůstává smysluplnou kontrolou i ve chvíli, kdy jednotlivé polohy smysl ztratily.

# %% [markdown]
# ### 7b. Přechodový děj znečistí průměr
#
# $\lambda$ je definovaný jako limita podél *atraktoru*, jenže orbita startuje mimo atraktor a
# chvíli jí trvá, než dorazí. Zprůměruj i tyhle rané iterace a odpověď je ošklivě vychýlená —
# a vychýlená tím nebezpečným směrem, k nule, takže silně periodické chování vypadá marginálně.

# %%
r_window = np.linspace(3.82, 3.86, 600)          # around the period-3 window
converged = lyapunov(r_window, n=20000, discard=2000)

fig, ax = plt.subplots()
for n_iter, style in [(20, ":"), (50, "-."), (200, "--")]:
    ax.plot(r_window, lyapunov(r_window, n=n_iter, discard=0), style, lw=1.1,
            label=f"n = {n_iter}, no transient discarded")
ax.plot(r_window, converged, "k", lw=1.4, label="n = 20,000, transient discarded")
ax.axhline(0, color="crimson", lw=0.7)
ax.set(xlabel="$r$", ylabel="$\\lambda$", title="Averaging over the transient flattens the window")
ax.legend(fontsize=8)
plt.show()

print(f"{'settings':>34}{'min lambda':>14}")
for n_iter in (20, 50, 200, 2000):
    lam_w = lyapunov(r_window, n=n_iter, discard=0)
    print(f"{f'n = {n_iter}, discard = 0':>34}{lam_w.min():>14.4f}")
print(f"{'n = 20,000, discard = 2,000':>34}{converged.min():>14.4f}   <- the real value")

# %% [markdown]
# Při $n = 20$ okno hlásí $\lambda \approx -0{,}23$ — devětkrát moc slabé a dost blízko nule na
# to, aby se dalo splést s marginálním chováním. Okno tam celou dobu doopravdy je; ten průměr
# jen ještě nezapomněl, odkud orbita vyrazila.
#
# Obecné poučení je `01_math_toolkit` §3 v jiném hávu: číslo, které vypadá zkonvergovaně, není
# zkonvergované číslo, a jediný způsob, jak to zjistit, je měnit to, v čem konverguješ.
#
# ### 7c. Všechna okna rozlišit nelze
#
# Zákeřnější past. Spočítej periodická okna v chaotické oblasti tím, že proskenuješ $r$ a
# zeptáš se, jak často je $\lambda < 0$. Odpověď závisí výhradně na tom, jak jemně skenuješ —
# a pořád roste.

# %%
for n_samples in (300, 1000, 4000, 12000):
    grid = np.linspace(3.5, 4.0, n_samples)
    lam_scan = lyapunov(grid, n=5000, discard=1000)
    print(f"{n_samples:>6,} samples over r in [3.5, 4.0]:  "
          f"{int(np.sum(lam_scan < -0.1)):>5} periodic windows found")

# %% [markdown]
# Ten počet se nikdy neustálí, protože periodická okna jsou **hustá**: mezi libovolnými dvěma
# je další. Žádný konečný sken je nemůže vyjmenovat a jakékoli tvrzení typu „podíl $r$, který
# je chaotický" potřebuje teorii míry, ne cyklus `for`. (Odpověď, kterou dal Jakobson, je, že
# chaotická množina má kladnou míru — takže chaos není náhoda na ostří nože — zatímco
# periodická okna jsou hustá, ale mají malou celkovou míru.)

# %% [markdown]
# ## 8. Srovnání: zobrazení versus toky
#
# Jednorozměrné zobrazení může být chaotické. Jednorozměrný *spojitý* systém ne — trajektorie
# na přímce se nemůže protnout sama se sebou, takže může jen konvergovat nebo divergovat. Aby
# mohl být tok chaotický, potřebuješ tři rozměry, a proto je standardním příkladem Lorenzův
# systém:
#
# $$\dot x = \sigma(y - x), \qquad \dot y = x(\rho - z) - y, \qquad \dot z = xy - \beta z$$
#
# Zajímavá je ta disipace: objemy ve fázovém prostoru se smršťují, takže všechno zkolabuje na
# množinu nulového objemu — a přesto se trajektorie na té množině nikdy neopakují. Ten objekt
# je **podivný atraktor**.
#
# Všimni si volby integrátoru. `cfphys.chaos.integrate_rk4` je Runge-Kutta čtvrtého řádu, ne
# symplektický Verlet z `06`. Lorenzův systém je disipativní — není tu žádná energie k
# zachování — takže záleží na přesnosti a RK4 je ten správný nástroj. Opačný obchod než
# u molekulární dynamiky.

# %%
traj = integrate_rk4(lorenz_rhs, [1.0, 1.0, 1.0], dt=0.004, steps=15000)
traj_b = integrate_rk4(lorenz_rhs, [1.0 + 1e-9, 1.0, 1.0], dt=0.004, steps=15000)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
axes[0].plot(traj[:, 0], traj[:, 2], lw=0.35, color="C0")
axes[0].set(xlabel="$x$", ylabel="$z$", title="The Lorenz attractor")
axes[0].grid(False)

t = np.arange(len(traj)) * 0.004
axes[1].semilogy(t, np.linalg.norm(traj - traj_b, axis=1) + 1e-18, lw=0.8)
axes[1].set(xlabel="time", ylabel="separation", title="Two starts, $10^{-9}$ apart")
plt.tight_layout()
plt.show()

print(f"phase-space volume contraction rate: {-(10 + 1 + 8 / 3):.4f} per unit time")
print(f"separation at t = 0 : 1.0e-09")
print(f"separation at t = 20: {np.linalg.norm(traj[5000] - traj_b[5000]):.3e}")
print(f"separation at t = 60: {np.linalg.norm(traj[-1] - traj_b[-1]):.3e}")

# %% [markdown]
# ### Entropie napříč diagramem
#
# A nakonec Shannonova entropie atraktoru — kolik z $[0, 1]$ orbita doopravdy obsadí. Je nulová
# na pevném bodě, přesně $\ln k$ na cyklu periody $k$ a velká v chaotických pásech.

# %%
r_ent = np.linspace(2.5, 4.0, 700)
ent = np.array([shannon_entropy(orbit(logistic, 0.4, 8000, r, discard=2000), bins=64)
                for r in r_ent])

fig, ax = plt.subplots()
ax.plot(r_ent, ent, lw=0.8)
for k, label in ((1, "$\\ln 1$"), (2, "$\\ln 2$"), (4, "$\\ln 4$"), (8, "$\\ln 8$")):
    ax.axhline(np.log(k), color="crimson", ls=":", lw=0.9)
    ax.text(2.52, np.log(k) + 0.04, label, color="crimson", fontsize=8)
ax.set(xlabel="$r$", ylabel="Shannon entropy $S$ (nats)",
       title="Entropy jumps by $\\ln 2$ at every period doubling")
plt.show()

for r_check, expect in ((2.8, "fixed point"), (3.3, "period 2"), (3.5, "period 4"), (3.9, "chaotic")):
    s = shannon_entropy(orbit(logistic, 0.4, 8000, r_check, discard=2000), bins=64)
    print(f"r = {r_check}: S = {s:.4f}   ({expect}; ln 2 = {np.log(2):.4f}, ln 4 = {np.log(4):.4f})")

# %% [markdown]
# To schodiště je přesné: každé zdvojení periody zdvojnásobí počet obsazených přihrádek, a tím
# přidá přesně $\ln 2$ k entropii. Je to nejčistší možná ilustrace toho, co entropie měří —
# ne nepořádek, ale logaritmus počtu stavů doopravdy ve hře, přesně jako v `02` §7.

# %% [markdown]
# ## 9. Cvičení
#
# 1. Stanové zobrazení $x_{n+1} = r\min(x, 1-x)$ má *roh*, ne hladké maximum. Spočítej jeho
#    bifurkační diagram a Ljapunovův exponent. Dostaneš Feigenbaumovu $\delta$? Co ta odpověď
#    říká o tom, čeho je „univerzalita" vlastně tvrzením?
# 2. Ověř numericky okno periody 3: při $r = 3{,}83$ najdi tři body cyklu řešením $f^3(x) = x$
#    a potvrď, že tam platí $|{(f^3)}'| < 1$.
# 3. §7a předpověděla horizont předpovědi jako $\ln(1/\delta_0)/\lambda$. Otestuj to: pro
#    $r \in \{3{,}6; 3{,}7; 3{,}9; 4{,}0\}$ změř, kolik iterací trvá poruše $10^{-16}$ dosáhnout
#    0,1, a vynes to proti $1/\lambda$. Je směrnice taková, jakou čekáš?
# 4. Odhadni největší Ljapunovův exponent Lennard-Jonesovy kapaliny ze sešitu `06`: pusť dvě
#    simulace, jejichž počáteční polohy se liší o $10^{-10}$, a nafituj růst vzdálenosti ve
#    fázovém prostoru. Pak spočítej horizont předpovědi v bezrozměrných časových jednotkách a
#    porovnej ho s délkou typického běhu.
#
# ## 10. Reference
#
# - Scherer, *Computational Physics*, 3. vyd. — kap. 22 je přímým zdrojem: §22.1.1 pevné body
#   a stabilita, §22.1.2 Ljapunovův exponent, §22.1.3 logistické zobrazení, §22.1.4 jeho pevné
#   body, §22.1.5 bifurkační diagram. §22.2–22.5 pokračují populační dynamikou,
#   Lotkou-Volterrou a reakčně-difúzními systémy.
# - Stickler & Schachinger, *Basic Concepts in Computational Physics*, 2. vyd. — materiál
#   o dynamických systémech a kapitoly o ODR, na kterých stojí `integrate_rk4`.
# - Feigenbaum, *Quantitative universality for a class of nonlinear transformations*,
#   J. Stat. Phys. 19 (1978) 25 — odkud pochází $\delta$.
# - Lorenz, *Deterministic nonperiodic flow*, J. Atmos. Sci. 20 (1963) 130 — systém z §8.
# - Implementace: `shared/cfphys/chaos/maps.py`, `shared/cfphys/chaos/flows.py`.
