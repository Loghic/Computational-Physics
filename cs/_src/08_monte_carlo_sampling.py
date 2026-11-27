# %% [markdown]
# # 08 — Monte Carlo: náhodná čísla, vzorkování, integrace
#
# **K čemu metoda je.** Monte Carlo nahradí výpočet, který neumíš udělat, střední hodnotou,
# kterou udělat umíš. Je to způsob, jak integrovat ve čtyřiceti rozměrech, jak vzorkovat
# rozdělení, které umíš vyhodnotit jen až na konstantu, a jak simulovat cokoli, co je ve své
# podstatě opravdu náhodné. A je to taky, jak to říká Klimova přednáška, *experimentální
# matematika*: k závěrům docházíš pozorováním místo dedukcí.
#
# Tenhle sešit je nářaďovna — odkud se berou náhodná čísla, jak z nich udělat vzorky rozdělení,
# které chceš, a jak z těch udělat integrály. Sešit `09` to všechno použije ke stavbě
# Metropolisova algoritmu; `10` k transportu částic.
#
# **Předpoklady:** `02_mechanics_statphys` §5, §7 (Maxwell-Boltzmann, Boltzmannův faktor).
# **Dál:** `09_metropolis_markov`, `10_mc_transport`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf

from cfphys.mc import (importance_integrate, inversion_exponential, lcg,
                       mc_integrate, rejection_sample)
from cfphys.util import observed_order, use_style

use_style()
rng = np.random.default_rng(2024)

# %% [markdown]
# ## 2. Teorie
#
# ### Pseudonáhodná čísla
#
# Počítač žádnou náhodu nemá. Má deterministickou posloupnost, která projde statistickými testy
# náhodnosti, generovanou iterováním zobrazení — což by po sešitu `05` mělo být povědomé.
# Klasickou volbou je **lineární kongruentní generátor**:
#
# $$x_{n+1} = (a x_n + c) \bmod m, \qquad u_n = x_n / m$$
#
# Levný a pro spoustu účelů dost dobrý, když jsou $a$, $c$ a $m$ zvolené dobře. Zvolené špatně
# selhává způsoby, které jsou v jednom rozměru neviditelné a ve třech katastrofální — §7 ukazuje
# nejslavnější příklad. Moderní generátory (Mersenne Twister, PCG64, xorshift) se tomu vyhýbají;
# `np.random.default_rng()` je PCG64 a používá ho všechno ostatní v téhle sbírce.
#
# ### Jak z uniformních čísel udělat libovolné rozdělení
#
# **Inverze.** Je-li $U$ uniformní na $[0,1)$, pak $X = F^{-1}(U)$ má distribuční funkci $F$.
# Pro exponenciální rozdělení se $F(x) = 1 - e^{-\lambda x}$ invertuje na
#
# $$x = -\frac{\ln(1-u)}{\lambda}$$
#
# Přesné, jedno uniformní číslo na vzorek, nic se nevyhazuje. Háček je, že potřebuješ $F^{-1}$
# v uzavřeném tvaru, což obvykle nemáš.
#
# **Zamítnutí.** Losuj bod uniformně z obdélníku obsahujícího graf $p$ a nech si ho, pokud
# padne pod křivku. Funguje pro *libovolné* $p$, které umíš vyhodnotit, i nenormované. Cenou je,
# že míra přijetí se rovná
#
# $$\frac{\text{plocha pod } p}{\text{plocha obdélníku}}$$
#
# takže špatně zvolená obálka vyhodí skoro všechno. Všimni si, co to znamená obráceně: míra
# přijetí *je* odhad toho integrálu.
#
# ### Monte Carlo integrace
#
# Napiš integrál jako střední hodnotu přes uniformně losované body:
#
# $$\int_\Omega f\,\mathrm{d}V = V\,\langle f \rangle \approx \frac{V}{N}\sum_{i=1}^{N} f(\mathbf{x}_i),
# \qquad \text{chyba} \approx \frac{V\sigma_f}{\sqrt{N}}$$
#
# **Chyba je $\mathcal{O}(N^{-1/2})$ a — v tomhle je celá pointa — ten exponent nezávisí na
# rozměru.** Mřížková metoda řádu $p$ v $d$ rozměrech konverguje jako $N^{-p/d}$, což se
# s rostoucím $d$ zhoršuje. Lichoběžníkové pravidlo ($p = 2$) poráží Monte Carlo pro $d < 4$,
# remizuje při $d = 4$ a pak prohrává — a při $d = 10$ je beznadějné. A protože konfigurační
# integrál pro $N$ částic má $3N$ rozměrů, tohle není okrajový případ; je to důvod, proč se
# statistická fyzika dělá Monte Carlem vůbec.
#
# ### Importance sampling
#
# Obyčejné Monte Carlo rozhazuje vzorky uniformně, což je plýtvání, když je $f$ soustředěné.
# Losuj místo toho z hustoty $p$ a převáž:
#
# $$\int f\,\mathrm{d}x = \int \frac{f(x)}{p(x)}\,p(x)\,\mathrm{d}x = \mathbb{E}_{x\sim p}\!\left[\frac{f(x)}{p(x)}\right]$$
#
# Estimátor je nestranný pro *libovolné* platné $p$, ale jeho rozptyl závisí výhradně na volbě.
# Ideál je $p \propto |f|$, což dá konstantní podíl a **nulový** rozptyl — nedosažitelné, protože
# znormovat to vyžaduje ten integrál, který počítáš. Praktické pravidlo:
#
# > Návrhová hustota nesmí mít tenčí ocasy než integrand. Příliš úzký návrh vyrábí vzácné vzorky
# > s obrovskými vahami a rozptyl může být nekonečný.
#
# §7 to předvádí: návrh jen trochu moc úzký je *horší* než vzorkovat uniformně.

# %% [markdown]
# ## 3. Jádro algoritmů
#
# Všechny čtyři se vejdou na jednu obrazovku. Z `cfphys/mc/sampling.py`:

# %%
def inversion_exponential_inline(u, rate=1.0):
    """F(x) = 1 - exp(-rate x)  =>  x = -ln(1-u)/rate."""
    return -np.log1p(-np.asarray(u)) / rate


def rejection_sample_inline(pdf, n, lo, hi, ceiling, rng):
    """Keep uniform points from the box that land under the curve."""
    kept, n_kept, n_tried = [], 0, 0
    while n_kept < n:
        x = rng.uniform(lo, hi, n)
        y = rng.uniform(0.0, ceiling, n)
        accepted = x[y < pdf(x)]
        kept.append(accepted)
        n_kept += accepted.size
        n_tried += n
    return np.concatenate(kept)[:n], n_kept / n_tried


def mc_integrate_inline(f, lo, hi, n, rng):
    """Volume times the sample mean, plus the standard error of that mean."""
    x = rng.uniform(lo, hi, n)
    return (hi - lo) * f(x).mean(), (hi - lo) * f(x).std(ddof=1) / np.sqrt(n)


def importance_integrate_inline(f, sampler, pdf, n, rng):
    """Mean of f(x)/p(x) over x drawn from p."""
    x = sampler(n, rng)
    w = f(x) / pdf(x)
    return w.mean(), w.std(ddof=1) / np.sqrt(n)


print("inversion, rejection, plain MC, importance MC")

# %% [markdown]
# ## 4. Minimální příklad: vzorkování dvou rozdělení
#
# Exponenciální inverzí a bimodální rozdělení bez invertovatelné distribuční funkce zamítnutím.

# %%
u = rng.random(200_000)
exp_samples = inversion_exponential(u, rate=1.5)


def bimodal(x):
    """Unnormalised, and its CDF has no closed form — rejection is the only easy route."""
    return np.exp(-((x - 1.2) ** 2) / 0.08) + 0.6 * np.exp(-((x - 2.6) ** 2) / 0.18)


rej_samples, acceptance = rejection_sample(bimodal, 200_000, 0.0, 4.0, 1.05, rng=rng)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
grid = np.linspace(0, 5, 400)
axes[0].hist(exp_samples, bins=80, range=(0, 5), density=True, color="0.75")
axes[0].plot(grid, 1.5 * np.exp(-1.5 * grid), "crimson", lw=1.8, label="exact pdf")
axes[0].set(xlabel="$x$", ylabel="density", title="Inversion: exponential")
axes[0].legend(fontsize=8)

grid2 = np.linspace(0, 4, 400)
norm = np.trapezoid(bimodal(grid2), grid2)
axes[1].hist(rej_samples, bins=80, range=(0, 4), density=True, color="0.75")
axes[1].plot(grid2, bimodal(grid2) / norm, "crimson", lw=1.8, label="target pdf")
axes[1].set(xlabel="$x$", ylabel="density", title="Rejection: a bimodal target")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"exponential: sample mean {exp_samples.mean():.4f}, exact 1/1.5 = {1/1.5:.4f}")
print(f"rejection  : acceptance rate {acceptance:.4f}")
print(f"             area under pdf / box area = {norm / (4.0 * 1.05):.4f}  <- the same number")

# %% [markdown]
# Míra přijetí a poměr ploch se shodují, jak musí. Ta identita stojí za zapamatování:
# **zamítací vzorkování tajně integruje** a podíl, který si necháš, je ta odpověď.

# %% [markdown]
# ## 5. Chování: integrace a její chybová úsečka
#
# Ostře špičatý integrand na $[0, 1]$, zvolený proto, že se přesná odpověď zná:
#
# $$I = \int_0^1 e^{-100(x - 1/2)^2}\,\mathrm{d}x = \sqrt{\frac{\pi}{100}}\,\mathrm{erf}(5)$$

# %%
def peaked(x):
    x = np.asarray(x)
    return np.exp(-100.0 * (x - 0.5) ** 2) * ((x >= 0.0) & (x <= 1.0))


exact = float(np.sqrt(np.pi / 100) * erf(5))

ns = np.array([100, 300, 1000, 3000, 10_000, 30_000, 100_000])
estimates, errors = [], []
for n in ns:
    est, err = mc_integrate(peaked, 0.0, 1.0, int(n), rng)
    estimates.append(est)
    errors.append(err)
estimates, errors = np.array(estimates), np.array(errors)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].errorbar(ns, estimates, yerr=errors, fmt="o-", capsize=3, label="estimate $\\pm$ 1 s.e.")
axes[0].axhline(exact, color="crimson", lw=1.2, label=f"exact = {exact:.6f}")
axes[0].set(xscale="log", xlabel="$N$ samples", ylabel="$I$", title="Converging, with honest error bars")
axes[0].legend(fontsize=8)

axes[1].loglog(ns, np.abs(estimates - exact), "o", label="actual error")
axes[1].loglog(ns, errors, "s-", lw=1, label="estimated s.e.")
axes[1].loglog(ns, errors[0] * np.sqrt(ns[0] / ns), "k--", lw=1, label="$N^{-1/2}$")
axes[1].set(xlabel="$N$ samples", ylabel="error", title="The $1/\\sqrt{N}$ law")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

print(f"measured convergence order: {observed_order(1 / ns, errors):.3f}   (expect 0.5)")
print(f"actual error within 1 s.e. in {int(np.sum(np.abs(estimates - exact) < errors))} of {len(ns)} runs")

# %% [markdown]
# Dvě věci si z toho odnes. Chyba opravdu klesá jako $N^{-1/2}$. A *odhadnutá* směrodatná chyba
# sleduje *skutečnou* chybu — Monte Carlo ti zadarmo řekne, jak moc se mýlí, což žádné
# deterministické kvadraturní pravidlo neumí.

# %% [markdown]
# ## 6. Kde Monte Carlo doopravdy vyhrává: rozměr
#
# Integruj $f(\mathbf{x}) = \exp(-|\mathbf{x}|^2)$ přes jednotkovou krychli v $d$ rozměrech.
# Přesná hodnota se faktorizuje, takže je známá v každém $d$. Porovnej tenzorovou
# lichoběžníkovou mřížku proti Monte Carlu **při stejném počtu vyhodnocení funkce**.

# %%
def gaussian_nd(x):
    x = np.asarray(x)
    if x.ndim == 1:                 # mc_integrate passes a flat array when d = 1
        x = x[:, None]
    return np.exp(-np.sum(x**2, axis=-1))


exact_1d = float(np.sqrt(np.pi) / 2 * erf(1))

rows = []
for dim in range(1, 8):
    exact_d = exact_1d ** dim
    m = max(2, int(round(20_000 ** (1 / dim))))        # points per axis
    n_grid = m ** dim

    axis = np.linspace(0, 1, m)
    mesh = np.meshgrid(*([axis] * dim), indexing="ij")
    vals = np.exp(-sum(g**2 for g in mesh))
    grid_est = vals
    for _ in range(dim):
        grid_est = np.trapezoid(grid_est, axis, axis=0)

    mc_est, mc_err = mc_integrate(gaussian_nd, [0.0] * dim, [1.0] * dim, n_grid, rng)
    rows.append((dim, m, n_grid, abs(float(grid_est) - exact_d) / exact_d,
                 abs(mc_est - exact_d) / exact_d))

fig, ax = plt.subplots()
dims = [r[0] for r in rows]
ax.semilogy(dims, [r[3] for r in rows], "o-", label="trapezoid grid")
ax.semilogy(dims, [r[4] for r in rows], "s-", label="Monte Carlo")
ax.set(xlabel="dimension $d$", ylabel="relative error",
       title="Same budget (~20,000 evaluations), increasing dimension")
ax.legend(fontsize=8)
plt.show()

print(f"{'d':>3}{'pts/axis':>10}{'total':>10}{'grid err':>12}{'MC err':>12}")
for dim, m, n_grid, g_err, m_err in rows:
    print(f"{dim:>3}{m:>10}{n_grid:>10}{g_err:>12.2e}{m_err:>12.2e}")

# %% [markdown]
# Přechod je přesně tam, kde teorie říká: mřížka je v nízkých rozměrech mnohem lepší a kolem
# $d \approx 5$–$6$ ji Monte Carlo předběhne a náskok dál roste. Mechanismus je vidět ve sloupci
# `pts/axis` — pevný rozpočet koupí čím dál míň bodů *na rozměr*, takže krok mřížky se stane
# beznadějným, zatímco Monte Carlo neví a nezajímá ho, kolik je rozměrů.
#
# Pro Lennard-Jonesův systém se 216 částicemi má konfigurační integrál 648 rozměrů. Žádná mřížka
# neexistuje. To je celé zdůvodnění sešitu `09`.

# %% [markdown]
# ## 7. Způsoby selhání
#
# ### 7a. Generátor, který selže až ve třech rozměrech
#
# RANDU ($a = 65539$, $c = 0$, $m = 2^{31}$) se roky dodával s mainframy IBM. Jeho výstup je
# uniformní, dvojice vypadají v pořádku a **trojice leží všechny na 15 rovinách**. Jakákoli
# simulace, která brala čísla po třech — poloha ve 3D, vektor rychlosti — vzorkovala z množiny
# nulové míry.
#
# Vada je algebraická: $x_{n+2} = 6x_{n+1} - 9x_n \pmod{2^{31}}$, takže
# $9u_n - 6u_{n+1} + u_{n+2}$ je vždycky celé číslo.

# %%
u_bad = lcg(60_000, seed=1)                      # RANDU
u_good = rng.random(60_000)                      # PCG64

combo_bad = 9 * u_bad[:-2] - 6 * u_bad[1:-1] + u_bad[2:]
combo_good = 9 * u_good[:-2] - 6 * u_good[1:-1] + u_good[2:]

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
axes[0].plot(u_bad[:-1], u_bad[1:], ",", color="k", alpha=0.3)
axes[0].set(xlabel="$u_n$", ylabel="$u_{n+1}$", title="RANDU pairs: looks perfect")
axes[0].grid(False)

axes[1].hist(combo_bad % 1.0, bins=120, range=(0, 1), color="C3")
axes[1].set(xlabel="$(9u_n - 6u_{n+1} + u_{n+2})$ mod 1", ylabel="count",
            title="RANDU triples: one single value")

axes[2].hist(combo_good % 1.0, bins=120, range=(0, 1), color="C0")
axes[2].set(xlabel="same combination", ylabel="count", title="PCG64: uniform, as it should be")
plt.tight_layout()
plt.show()

print(f"RANDU: mean {u_bad.mean():.5f}, std {u_bad.std():.5f}   (both look fine)")
print(f"RANDU: distinct values of the combination mod 1 : "
      f"{len(np.unique(np.round(combo_bad % 1.0, 9)))}")
print(f"RANDU: maximum deviation from an integer        : "
      f"{np.abs(combo_bad - np.round(combo_bad)).max():.1e}")
print(f"RANDU: number of planes the triples occupy      : "
      f"{len(set(np.round(combo_bad).astype(int)))}")
print(f"PCG64: distinct values of the combination mod 1 : "
      f"{len(np.unique(np.round(combo_good % 1.0, 9))):,}")

# %% [markdown]
# Odchylka od celého čísla je přesně nula — ne malá, *nula*. Každá střední hodnota, rozptyl i
# jednorozměrný histogram, které RANDU vyrobí, jsou bez vady. Poučení není „LCG jsou špatné",
# ale že **testování generátoru v jednom rozměru ti neřekne nic o tom, jak se bude chovat
# v rozměru, ve kterém ho použiješ**.
#
# ### 7b. Návrh užší než integrand
#
# Importance sampling je nestranný pro libovolný návrh, takže špatný návrh se neprojeví jako
# špatná odpověď — projeví se jako špatná *chybová úsečka*, nebo jako estimátor, který potichu
# odmítá konvergovat.

# %%
plain_est, plain_err = mc_integrate(peaked, 0.0, 1.0, 20_000, rng)

sigmas = [0.03, 0.05, float(1 / np.sqrt(200)), 0.10, 0.15, 0.25, 0.40]
results = []
for sigma in sigmas:
    sampler = lambda n, r, s=sigma: r.normal(0.5, s, n)
    pdf = lambda x, s=sigma: np.exp(-((np.asarray(x) - 0.5) ** 2) / (2 * s * s)) / (s * np.sqrt(2 * np.pi))
    est, err = importance_integrate(peaked, sampler, pdf, 20_000, rng)
    results.append((sigma, est, err, (plain_err / err) ** 2))

fig, ax = plt.subplots()
ax.semilogy([r[0] for r in results], [r[3] for r in results], "o-")
ax.axhline(1.0, color="crimson", lw=1, ls="--", label="no better than uniform sampling")
ax.axvline(1 / np.sqrt(200), color="grey", ls=":", lw=1)
ax.text(1 / np.sqrt(200) + 0.005, 0.5, "integrand's own width", fontsize=8, color="grey")
ax.set(xlabel="proposal width $\\sigma$", ylabel="variance reduction factor",
       title="Importance sampling: there is an optimum, and a wrong side of it")
ax.legend(fontsize=8)
plt.show()

print(f"exact                      {exact:.6f}")
print(f"plain uniform MC           {plain_est:.6f} +/- {plain_err:.6f}\n")
print(f"{'sigma':>8}{'estimate':>12}{'std err':>12}{'variance reduction':>22}")
for sigma, est, err, ratio in results:
    if err < 1e-9:
        note, shown = "  <- ZERO variance: p is exactly proportional to f", "exact"
    elif ratio < 1:
        note, shown = "  <- WORSE than uniform", f"{ratio:.1f}x"
    else:
        note, shown = "", f"{ratio:.1f}x"
    print(f"{sigma:>8.4f}{est:>12.6f}{err:>12.6f}{shown:>22}{note}")

# %% [markdown]
# Podívej se nejdřív na $\sigma = 1/\sqrt{200} \approx 0{,}0707$: návrh je pak *přesně* úměrný
# integrandu, $f/p$ je konstanta a směrodatná chyba je identicky nula. To je teoretické optimum
# z §2, jak se objevuje ve skutečném výpočtu. Je to taky prakticky k ničemu — jeho sestrojení
# vyžadovalo znát odpověď — ale určuje to, na co míříš.
#
# Teď ten zajímavý směr. Při $\sigma = 0{,}03$ je návrh užší než integrand a importance sampling
# je *horší* než nedělat nic. Mechanismus: těch pár vzorků, které spadnou do ocasů integrandu,
# dostane váhy $f/p$ obrovské, a hrstka obřích vah je přesně to, jak vypadá vysoký rozptyl.
# Zužuj dál a rozptyl diverguje — estimátor zůstane nestranný a stane se k ničemu, což je ta
# nejhorší kombinace, jaká existuje, protože se neohlásí.
#
# Optimum sedí blízko vlastní šířky integrandu, $1/\sqrt{200} \approx 0{,}071$, a být *příliš
# široký* stojí mnohem míň než být příliš úzký. Ta asymetrie je praktické pravidlo: **když si
# nejsi jistý, použij návrh s těžšími ocasy, než myslíš, že potřebuješ.**
#
# ### 7c. Důvěra chybové úsečce estimátoru s těžkými ocasy
#
# Hlášená směrodatná chyba je sama výběrová statistika. Je-li rozptyl nekonečný, je její odhad
# bezcenný — a pořád vypíše uklidňivě malé číslo.

# %%
def cauchy_tailed(x):
    """An integrand whose square is not integrable against a uniform proposal."""
    return 1.0 / np.sqrt(np.abs(x) + 1e-12)


def honesty_check(f, n, trials=400):
    """Compare the actual spread of estimates against the error bar they report."""
    ests, errs = zip(*(mc_integrate(f, 0.0, 1.0, n, rng) for _ in range(trials)))
    ests, errs = np.array(ests), np.array(errs)
    return ests.std(), errs.mean()


print(f"{'integrand':<34}{'N':>8}{'true spread':>14}{'reported s.e.':>15}{'ratio':>8}")
for label, f in (("peaked Gaussian (finite variance)", peaked),
                 ("x^(-1/2)  (INFINITE variance)", cauchy_tailed)):
    for n in (1_000, 10_000):
        spread, reported = honesty_check(f, n)
        print(f"{label:<34}{n:>8,}{spread:>14.5f}{reported:>15.5f}{spread / reported:>8.2f}")

# %% [markdown]
# Tady $\int_0^1 x^{-1/2}\,\mathrm{d}x = 2$ konverguje, takže estimátor je v pořádku, ale
# $\int_0^1 x^{-1}\,\mathrm{d}x$ diverguje, takže *rozptyl* je nekonečný.
#
# Jeden běh by to neukázal, a proto ta kontrola celý odhad 400krát zopakuje a porovná skutečný
# rozptyl odpovědí s chybovou úsečkou, kterou hlásí. U slušného integrandu je poměr v obou
# případech 1,0 — chybová úsečka je poctivá. U $x^{-1/2}$ je výrazně nad 1 a **s rostoucím $N$
# roste** místo aby se ustálil: ten občasný obrovský vzorek, který by odhad rozptylu opravil, je
# z podstaty vzácný, takže víc vzorkování problém odhalí místo aby ho vyléčilo.
#
# Pravidlo tedy je kontrolovat chování ocasů $f^2$, ne jen $f$. Integrál může konvergovat,
# zatímco jeho Monte Carlo estimátor nemá vůbec žádnou platnou chybovou úsečku, a nic na výstupu
# ti to neřekne.

# %% [markdown]
# ## 8. Cena a srovnání
#
# | Metoda | Škálování chyby | Použij, když |
# |---|---|---|
# | Lichoběžník / Simpson | $N^{-2/d}$, $N^{-4/d}$ | $d \lesssim 4$ a integrand je hladký |
# | Gaussova kvadratura | spektrální v $d = 1$ | nízké $d$, velmi hladké, známá váhová funkce |
# | **Obyčejné Monte Carlo** | $N^{-1/2}$, libovolné $d$ | vysoké $d$ nebo nepříjemná oblast |
# | **Importance sampling** | $N^{-1/2}$ s menší konstantou | zhruba víš, kde je $f$ velké |
# | Kvazi-Monte Carlo (Sobol) | $\approx N^{-1}$ | střední $d$, hladké $f$ |
# | **Metropolis** (`09`) | $N^{-1/2}$, korelované | $p$ umíš vyhodnotit jen až na konstantu |
#
# Dvě věci stojí za jasné řečení.
#
# **Monte Carlo není rychlé.** $N^{-1/2}$ je příšerná rychlost — tři další číslice stojí milionkrát
# víc práce. Vyhrává jen proto, že každá alternativa je ve vysokých rozměrech horší. Všechno
# řemeslo v Monte Carlu jde do zmenšování té *konstanty*, a přesně to dělá importance sampling,
# řídicí proměnné, antitetické proměnné i stratifikace.
#
# **Krok k Metropolisovi.** Importance sampling potřebuje $p$, ze kterého umíš losovat i ho
# vyhodnotit, normované. Pro Boltzmannovo rozdělení $p \propto e^{-E/k_BT}$ je tou normalizací
# partiční funkce — nedostupná pro jakýkoli zajímavý systém. Metropolisův algoritmus tomu
# uteče sestrojením Markovova řetězce, jehož stacionárním rozdělením je $p$, a to jen pomocí
# *poměrů* $p$, ve kterých se normalizace vykrátí. To je sešit `09`.

# %% [markdown]
# ## 9. Cvičení
#
# 1. Odhadni $\pi$ házením bodů do čtvrtkruhu. Kolik vzorků potřebuješ na tři správné číslice?
#    Na šest? Sedí to s $N^{-1/2}$?
# 2. Implementuj Box-Mullerovu transformaci (dvě uniformní $\to$ dvě standardní normální) a ověř
#    ji proti `rng.normal`. Pak implementuj Marsagliovu polární variantu, což je zamítací metoda,
#    a porovnej rychlosti. Proč je zamítací verze často rychlejší, přestože vzorky vyhazuje?
# 3. Najdi hodnoty $a$, $c$, $m$, pro které má LCG krátkou periodu, a změř ji. Pak ověř
#    Hullovy-Dobellovy podmínky pro plnou periodu a zkontroluj jednu sadu, která je splňuje.
# 4. Použij importance sampling na opravdu těžkou úlohu: odhadni $P(X > 5)$ pro standardní
#    normální rozdělení — asi $2{,}9 \times 10^{-7}$ — z 10 000 vzorků. Obyčejné vzorkování
#    skoro jistě vrátí přesně nulu. Použij posunutý normální návrh a dostaň tři správné číslice.
#
# ## 10. Reference
#
# - Scherer, *Computational Physics*, 3. vyd. — kap. 9 je přímým zdrojem: §9.1 základní
#   statistika, §9.2 generátory náhodných čísel (§9.2.1 lineární kongruentní, §9.2.2 xorshift,
#   §9.2.5 náhodná čísla s daným rozdělením), §9.3 Monte Carlo integrace (§9.3.5 prosté
#   vzorkování, §9.3.6 importance sampling, §9.3.7 Metropolisův algoritmus).
# - Stickler & Schachinger, *Basic Concepts in Computational Physics*, 2. vyd. — kapitoly
#   o náhodných číslech a stochastických metodách.
# - Klimo, *Počítačová fyzika 1*, přednáška 3 (`refs/2025/lekce3.pptx`) — Monte Carlo jako
#   experimentální matematika, vzorkování inverzí a zamítnutím.
# - `refs/Literatura/Monte Carlo/MC.pdf`, `MC2Final.pdf` — vlastní poznámky k předmětu.
# - Referenční implementace: `refs/2025/Priklady/mcint.ipynb`.
# - Marsaglia, *Random numbers fall mainly in the planes*, PNAS 61 (1968) 25 — článek, který
#   RANDU odhalil.
