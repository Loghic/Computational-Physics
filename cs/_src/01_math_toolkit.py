# %% [markdown]
# # 01 — Matematický základ
#
# **K čemu to je.** Téměř každá metoda v této sbírce stojí na čtyřech myšlenkách:
# Taylorův rozvoj, konečné diference, Gaussova (divergenční) věta a podmínka stability.
# Tento sešit každou z nich představí nejdřív slovy, pak rovnicí a nakonec kódem, který si
# můžeš spustit. Fyzika tu ještě není — tohle je slovník, který fyzikální sešity předpokládají.
#
# Úvodní sešity (`01`–`03`) mají jiný tvar než sešity o metodách: místo jednoho algoritmu
# prozkoumaného z deseti stran procházejí několik pojmů, každý se stejnými třemi kroky —
# *co to znamená*, *rovnice*, *kód*.
#
# **Předpoklady:** žádné.
# **Navazuje na to:** každý sešit od `04` dál. Sešity o PDR (`12`–`15`) se opírají hlavně
# o §2–§4 a §6.

# %%
import numpy as np
import matplotlib.pyplot as plt

from cfphys.util import observed_order, refine, use_style

use_style()
rng = np.random.default_rng(0)

# %% [markdown]
# ## 1. Taylorův rozvoj — jediná myšlenka pod vším
#
# **Slovy.** Pokud znáš hodnotu funkce a její derivace v jednom bodě, umíš odhadnout
# hodnotu kousek vedle. Čím dál jdeš, tím víc derivací potřebuješ. Každé numerické schéma
# v tomhle repozitáři je ve skutečnosti Taylorův rozvoj, který někdo useknul.
#
# **Rovnice.**
#
# $$f(x+h) = f(x) + h f'(x) + \frac{h^2}{2!} f''(x) + \frac{h^3}{3!} f'''(x) + \dots$$
#
# Člen, který zahodíš, je chyba, kterou přijímáš. Usekneš-li za $h f'$, je chyba úměrná
# $h^2$; usekneš-li za členem s $h^2$, je úměrná $h^3$.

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
# Každý další člen přidá zhruba jednu správnou číslici *pro tohle konkrétní $h$*. Skutečný
# přínos je ale v tom, jak rychle chyba klesá, když zmenšíš $h$ — tomu se říká **řád
# přesnosti** a je to téma další sekce.

# %% [markdown]
# ## 2. Konečné diference a řád přesnosti
#
# **Slovy.** Derivace je limita podílu. Počítač limity dělat neumí, takže se zastaví u
# malého, ale konečného $h$. To, které sousední body použiješ, rozhoduje o tom, jak velká
# chyba zbude.
#
# **Rovnice.** Přeuspořádáním Taylorova rozvoje dostaneme
#
# $$f'(x) \approx \frac{f(x+h) - f(x)}{h} \quad\text{(dopředná, chyba } \mathcal{O}(h)\text{)}$$
# $$f'(x) \approx \frac{f(x+h) - f(x-h)}{2h} \quad\text{(centrální, chyba } \mathcal{O}(h^2)\text{)}$$
# $$f''(x) \approx \frac{f(x+h) - 2f(x) + f(x-h)}{h^2} \quad\text{(chyba } \mathcal{O}(h^2)\text{)}$$
#
# Centrální vzorec je lepší zadarmo: členy $h^2 f''$ z $f(x+h)$ a $f(x-h)$ mají opačné
# znaménko a vyruší se. V tom vyrušení je celý trik.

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
# **Jak graf číst.** V log-log souřadnicích je mocninný zákon $\text{chyba} \propto h^p$
# přímka se směrnicí $p$. Odečíst tuhle směrnici ze studie zjemňování sítě je standardní
# způsob, jak ověřit, že implementace skutečně dosahuje řádu, který odvození slibovalo —
# pokud jsi odvodil schéma druhého řádu a naměříš 1.0, máš chybu v kódu. Každý sešit o
# metodě v této sbírce tohle měření opakuje ve své sekci 6.

# %% [markdown]
# ## 3. Kde to selže: chyba useknutí versus zaokrouhlovací chyba
#
# **Slovy.** „Menší $h$ je přesnější" platí jen z poloviny. Chyba useknutí s $h$ opravdu
# klesá — jenže $f(x+h) - f(x)$ odečítá dvě téměř stejná čísla a `double` pojme jen asi
# 16 číslic. Zmenši $h$ příliš a odečítáš šum od šumu.
#
# **Rovnice.** Celková chyba se chová zhruba jako
#
# $$E(h) \approx \underbrace{C h^p}_{\text{useknutí}} + \underbrace{\frac{\varepsilon}{h}}_{\text{zaokrouhlení}}, \qquad \varepsilon \approx 2.2 \times 10^{-16}$$
#
# což má **minimum**, ne limitu. Existuje nejlepší $h$ a jít pod něj věci zhoršuje.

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
# Proto nikdo nepočítá derivace diferencemi, pokud se tomu může vyhnout, a proto se studie
# zjemňování později v téhle sbírce zastavují dávno před $h \to 0$: za minimem přestává
# naměřený řád cokoli znamenat.

# %% [markdown]
# ## 4. Gradient, divergence, Laplaceův operátor
#
# **Slovy.**
#
# - **Gradient** $\nabla f$ — dovnitř skalár, ven vektor. Ukazuje do kopce, délka je strmost.
# - **Divergence** $\nabla \cdot \mathbf{F}$ — dovnitř vektor, ven skalár. Kolik pole z bodu
#   vytéká: kladná je zdroj, záporná propad.
# - **Laplaceův operátor** $\nabla^2 f = \nabla \cdot \nabla f$ — o kolik se bod liší od
#   průměru svých sousedů. Nula znamená dokonale hladký.
#
# **Rovnice.** Ve 3D kartézských souřadnicích
#
# $$\nabla f = \left(\partial_x f,\ \partial_y f,\ \partial_z f\right), \qquad
# \nabla \cdot \mathbf{F} = \partial_x F_x + \partial_y F_y + \partial_z F_z, \qquad
# \nabla^2 f = \partial_{xx} f + \partial_{yy} f + \partial_{zz} f$$
#
# Diskrétně se každé $\partial$ nahradí jednou z diferencí z §2.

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
# Laplaceův operátor je ve vrcholu záporný (bod je nad průměrem svých sousedů) a kladný v
# okrajích. Přesně tahle znaménková konvence je důvod, proč rovnice vedení tepla
# $\partial_t u = \alpha \nabla^2 u$ hrbolky zplošťuje — viz sešit `12`.
#
# U těch tří čísel chyby se vyplatí zastavit, protože oba jevy se opakují všude:
#
# - **Okraj oblasti je o řád horší než vnitřek.** Na hranici není z jedné strany soused,
#   takže `np.gradient` sáhne po jednostranném vzorci. Zacházení s okrajovými podmínkami je
#   místo, kde většina PDR kódů ztrácí přesnost a kde bydlí většina jejich chyb.
# - **Dvojí derivování není totéž co druhá diference.** Dvojí použití `np.gradient` dá
#   stencil $(f_{i+2} - 2f_i + f_{i-2})/(2h)^2$ — přeskakuje prostřední sousedy a nese
#   čtyřnásobek chyby useknutí oproti kompaktnímu $(f_{i+1} - 2f_i + f_{i-1})/h^2$. Stejný
#   řád, čtyřikrát větší konstanta. Laplaceův operátor stavěj přímo.

# %% [markdown]
# ## 5. Gaussova věta, ověřená numericky
#
# **Slovy.** Co vyteče stěnami, rovná se tomu, co se uvnitř vyrobí. Buď spočítáš tok
# povrchem krabice, nebo sečteš zdroje v jejím objemu — vyjde stejné číslo. Tohle je
# nejdůležitější identita v celé sbírce: je to důvod, proč metoda konečných objemů (sešit
# `13`) zachovává hmotu přesně, a důvod, proč jsou Eulerovy rovnice (sešit `16`) psané tak,
# jak jsou.
#
# **Rovnice.**
#
# $$\oint_{\partial V} \mathbf{F} \cdot \mathbf{n}\, \mathrm{d}S = \int_V \nabla \cdot \mathbf{F}\, \mathrm{d}V$$
#
# **Test.** Vezmi $\mathbf{F} = (x^2, y^2, z^2)$ na jednotkové krychli. Pak je
# $\nabla \cdot \mathbf{F} = 2(x+y+z)$ a obě strany mají vyjít přesně 3.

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
# Dva naprosto odlišné výpočty — jeden přes 2D slupku, druhý přes 3D vnitřek — se shodují
# na deset číslic. Když schéma konečných objemů aktualizuje buňku jen pomocí toků přes její
# stěny, je to právě tahle identita, která zaručuje, že co opustí jednu buňku, vstoupí do
# sousední, takže se celek zachovává až na zaokrouhlovací chybu, ať je síť jakkoli hrubá.

# %% [markdown]
# ## 6. Klasifikace PDR: proč musí metoda sedět k rovnici
#
# **Slovy.** Parciální diferenciální rovnice druhého řádu se dělí na tři druhy a chovají se
# tak odlišně, že schéma vhodné pro jeden je pro druhý obvykle špatně.
#
# | Typ | Kanonická rovnice | Chování | Informace se šíří |
# |---|---|---|---|
# | **Hyperbolická** | $\partial_{tt}u = c^2 \partial_{xx}u$, nebo advekce $\partial_t u + a\partial_x u = 0$ | přenáší, drží ostré hrany, tvoří rázové vlny | konečnou rychlostí, po charakteristikách |
# | **Parabolická** | $\partial_t u = \alpha \partial_{xx} u$ | vyhlazuje, maže detail, nevratná | okamžitě, všude |
# | **Eliptická** | $\nabla^2 u = f$ | čas v ní vůbec není; ustálený stav | okamžitě, všude |
#
# **Proč na tom záleží.** Hyperbolické úlohy potřebují protiproudé schéma a limitery a mají
# CFL omezení. Parabolické jsou tuhé (stiff) a obvykle chtějí implicitní schéma. Eliptické
# jsou lineární soustava, ne postup v čase. Sešity `12`–`21` jsou z velké části prohlídkou
# důsledků.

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
# Advektovaný puls se taky rozmazal — přitom měl ostré hrany udržet. To rozmazání je
# *numerická* difúze zavedená protiproudým schématem prvního řádu, ne fyzika. Zbavit se jí
# bez toho, aby vznikly falešné oscilace, je celé téma limiterů toku v sešitě `13`.

# %% [markdown]
# ## 7. Stabilita: CFL podmínka
#
# **Slovy.** Explicitní schéma aktualizuje každý bod z jeho bezprostředních sousedů. Pokud
# fyzikální signál urazí za jeden časový krok víc než jednu buňku, schéma má použít
# informaci, kterou nemá, a odpoví tím, že exploduje. Řešením je strop na $\Delta t$.
#
# **Rovnice.** Pro advekci rychlostí $a$ na síti s krokem $\Delta x$ musí Courantovo číslo
# splňovat
#
# $$C = \frac{|a| \Delta t}{\Delta x} \le 1$$
#
# **Pozor na asymetrii.** Stabilita není přesnost. Stabilní schéma může být ošklivě špatně;
# nestabilní je zaručeně k ničemu, obvykle během pár set kroků.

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
# Při $C = 1.05$ není vrchol jen trochu moc velký — je astronomicky velký a roste
# geometricky. To je podpis nestability: chyba se každý jediný krok násobí faktorem větším
# než jedna. Jestli někdy nějaká simulace v téhle sbírce vyrobí `nan`, tohle je první věc,
# kterou zkontrolovat.

# %% [markdown]
# ## 8. Cvičení
#
# 1. Odvoď centrální diferenci čtvrtého řádu pro $f'$ z pěti bodů $x \pm 2h, x \pm h, x$.
#    Ověř pomocí `observed_order`, že naměříš směrnici 4, a najdi, kde u ní převezme vládu
#    zaokrouhlovací chyba — je nejlepší $h$ větší, nebo menší než u vzorce druhého řádu?
# 2. Sekce 5 použila $\mathbf{F} = (x^2, y^2, z^2)$, které má hladkou divergenci. Zkus
#    $\mathbf{F} = (\sin(5x), 0, 0)$ a opakovaně půl počet vzorků na povrchu. Jaký řád
#    konvergence ti obdélníkové pravidlo dá?
# 3. Schéma FTCS pro difúzi má vlastní mez stability, $\alpha \Delta t / \Delta x^2 \le 1/2$.
#    Najdi ji experimentálně. Proč je tohle omezení při zjemňování sítě mnohem bolestivější
#    než advekční CFL?
# 4. Čtvercový puls v §6 se při advekci rozmazal. Změř to rozmazání: sleduj šířku pulsu jako
#    funkci počtu kroků a ukaž, že roste jako $\sqrt{\text{kroky}}$ — protiproudé schéma se
#    opravdu chová jako rovnice difúze.

# %% [markdown]
# ## 9. Reference
#
# - Scherer, *Computational Physics*, 3. vyd. — kap. 1 (analýza chyb, zaokrouhlení vs.
#   useknutí), kap. 3 (numerické derivování), kap. 12.1 (klasifikace diferenciálních rovnic),
#   kap. 12.2.2 (analýza stability).
# - Stickler & Schachinger, *Basic Concepts in Computational Physics*, 2. vyd. — kapitoly
#   o numerických chybách a ODR.
# - Kuchařík, *Diskretizace rovnic* (`refs/PF2/discr_cz.pdf`) — str. 1–4 pokrývají přesně
#   diferenční stencily z §2 a jsou zdrojem české terminologie použité v tomhle sešitě.
# - `refs/Literatura/Úvod do počítačových simulací.pdf` — český úvod do simulací.
