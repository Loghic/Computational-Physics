# %% [markdown]
# # 00 — Začni tady
#
# Tohle je sbírka na opakování počítačové fyziky zaměřená na kód: česky a anglicky, stejný
# obsah, postavená z Počítačové fyziky 1 a 2 na FJFI ČVUT a rozšířená tam, kde to dávalo smysl.
#
# Není to učebnice ani kurz. Je to to, co po kurzu zbyde, uspořádané tak, aby se metoda dala
# znovu naučit za dvacet minut tím, že si ji přečteš a spustíš.

# %% [markdown]
# ## 1. Dohoda
#
# Každý sešit o metodě slibuje totéž:
#
# - **Dá se z něj opakovat bez otevřených knih.** Teoretické sekce jsou zhuštěné, ale úplné
#   natolik, abys metodu dokázal zrekonstruovat.
# - **Každé tvrzení je spustitelné.** Když sešit tvrdí, že je schéma druhého řádu, tak ten řád
#   změří a vypíše číslo. Kdyby číslo vyšlo špatně, opravil by se sešit — ne ta věta.
# - **Ukazuje selhání, ne jen úspěch.** Každý sešit o metodě má sekci, která metodu schválně
#   rozbije, protože rozpoznat konkrétní selhání později ve vlastním kódu je cennější než další
#   čistý výsledek.
# - **Reference jsou skutečné.** `references.md` mapuje každý sešit na konkrétní kapitoly knih,
#   přednáškové slidy a články, které existují v `refs/`. Nic není citováno z paměti.

# %% [markdown]
# ## 2. Jak je sešit o metodě uspořádaný
#
# Stejných deset sekcí, ve stejném pořadí, pokaždé. Sekce 1–5 a 10 jsou vždy; 6–9 tam, kde
# něco znamenají.
#
# | § | Co |
# |---|---|
# | 1 | Hlavička — k čemu metoda je, co si přečíst předtím, na co navazuje |
# | 2 | Teorie — rovnice, zhuštěně, s odkazem zpátky na potřebnou sekci úvodního sešitu |
# | 3 | Jádro algoritmu, vypsané přímo tady — těch 10–30 řádků, které *jsou* ta metoda |
# | 4 | Minimální spustitelný příklad |
# | 5 | Chování — charakteristický diagnostický graf |
# | 6 | Konvergence nebo stabilita — naměřený řád, CFL mez, sken časového kroku |
# | 7 | **Způsoby selhání** — metoda, schválně rozbitá |
# | 8 | Cena a srovnání — složitost, škálování, kdy bys sáhl po něčem jiném |
# | 9 | Cvičení — bez řešení |
# | 10 | Reference |
#
# Úvodní sešity (`01`–`03`) tenhle vzorec porušují: procházejí několik pojmů, každý s kroky
# *co to znamená*, *rovnice*, *kód*.

# %% [markdown]
# ## 3. Nastavení
#
# ```sh
# uv sync
# uv run python -m ipykernel install --prefix .venv --name python3
# uv run jupyter lab
# ```
#
# Sešit `23` (PINNs) navíc potřebuje `uv sync --extra ml` kvůli PyTorchi. Nic jiného ho
# nepotřebuje.
#
# `shared/` se ke kernelu dostane přes `PYTHONPATH`, který nastavuje `.env` (VS Code ho čte
# sám) a `build.py`. Je to záměr: `uv sync` sice `cfphys` nainstaluje jako editovatelný
# balíček, ale dělá to přes soubor `.pth`, který uv na macOS pořád označuje jako skrytý, a
# od Pythonu 3.13 `site.py` skryté `.pth` soubory tiše přeskakuje. Pokud někdy uvidíš
# `ModuleNotFoundError: No module named 'cfphys'`, tohle je důvod.

# %%
import sys
import importlib.metadata as md

import numpy as np

import cfphys

print(f"python  {sys.version.split()[0]}")
for pkg in ("numpy", "scipy", "matplotlib", "sympy"):
    print(f"{pkg:12s}{md.version(pkg)}")
try:
    print(f"{'torch':12s}{md.version('torch')}   (optional, notebook 23 only)")
except md.PackageNotFoundError:
    print(f"{'torch':12s}not installed   (only notebook 23 needs it: uv sync --extra ml)")

print(f"\ncfphys loaded from {cfphys.__file__}")

# %% [markdown]
# ## 4. Sešity se generují — edituj zdroje
#
# Každý sešit je napsaný jako `.py` ve formátu percent v `en/_src/` nebo `cs/_src/` a
# převádí ho `build.py`:
#
# ```sh
# uv run python build.py                     # přegeneruj a spusť všechno
# uv run python build.py cs/_src/06_*.py     # jen jeden
# uv run python build.py --no-exec           # převeď bez spouštění
# uv run python check_parity.py              # jsou oba stromy pořád identické?
# ```
#
# **Editace `.ipynb` napřímo se při dalším buildu ztratí.** Edituj soubor v `_src/`.
#
# Tohle uspořádání existuje ze dvou důvodů: zdroje ve formátu percent se v gitu pořádně
# diffují a dvojjazyčné úpravy textu zůstávají levné. Odevzdané `.ipynb` nesou svoje výstupy,
# takže se na GitHubu zobrazí správně, aniž by je někdo musel spouštět.

# %% [markdown]
# ## 5. Dva stromy a jedna implementace
#
# ```
# shared/cfphys/     každá implementace, přesně jedna kopie
# en/_src/*.py  ->  en/*.ipynb      anglický text
# cs/_src/*.py  ->  cs/*.ipynb      český text
# ```
#
# `en/` a `cs/` se liší **jen** v markdownu. Kódové buňky jsou bajt po bajtu stejné a
# `check_parity.py` to vynucuje. Chyba opravená v `cfphys` je opravená v obou jazycích
# najednou; výsledek, který se změní, se změní v obou.
#
# Identifikátory, názvy souborů a všechno uvnitř `cfphys` jsou v obou stromech anglicky.
# Česká terminologie v `cs/` se drží Kuchaříkových vlastních českých slidů
# (`refs/PF2/discr_cz.pdf`, `cfd_cz.pdf`) místo aby se vymýšlela.
#
# Sešity o metodách navíc vypisují jádro svého algoritmu přímo v textu, takže si metodu
# přečteš, aniž bys otevíral balíček — a pak ověří, že se ta vypsaná kopie shoduje se
# sdílenou.

# %%
from cfphys.md import cubic_lattice, lj_forces, maxwell_velocities, remove_drift, run
from cfphys.util import observed_order, refine

pos, box = cubic_lattice(4, 0.8)
vel = remove_drift(maxwell_velocities(len(pos), 1.0, rng=np.random.default_rng(0)))
_, _, history = run(pos, vel, 0.004, 500, lambda p: lj_forces(p, box), sample_every=50)

drift = np.ptp(history["total"]) / abs(history["total"][0])
print(f"a 64-particle Lennard-Jones liquid, 500 steps")
print(f"relative energy drift: {drift:.2e}   (should be ~1e-4; see notebook 06)")

# %% [markdown]
# ## 6. Mapa
#
# | Část | Sešity | Co |
# |---|---|---|
# | **Úvodní** | `01` `02` `03` | matematika, mechanika a teorie polí, které zbytek předpokládá |
# | **1 — Základy** | `04` `05` | kompilované vs. interpretované, ladění a profilování; chaos |
# | **2 — Částice** | `06`–`11` | molekulární dynamika, Monte Carlo, Metropolis, transport, PIC a stromové kódy |
# | **3 — Diskretizace PDR** | `12`–`15` | konečné diference, konečné objemy, konečné prvky, FDTD |
# | **4 — Hydrodynamika** | `16`–`21` | Eulerovy rovnice, sítě, Lagrangeovská hydrodynamika, ALE, multi-materiál, fyzikální modely |
# | **5 — Data** | `22`–`25` | neuronové sítě, PINNs, genetické algoritmy, kriging |
#
# `INDEX.md` dává druhý pohled: téma ke zkoušce → sešit.
#
# **Jestli začínáš od nuly**, čti `01`, pak `02`, pak `06`. Tenhle řetězec — Taylorův rozvoj →
# Newtonovy zákony → molekulární dynamika — je nejkratší cesta od „umím derivovat" k „nasimuloval
# jsem kapalinu".
#
# **Jestli jsi tu kvůli hydrodynamice**, čti `01` §4–§6, pak `03` §4 (materiálová derivace),
# pak `16`. Sekce `03` §4 je ta, po které rozdíl mezi Lagrangeovským a Eulerovským popisem
# přestane být libovolný.

# %% [markdown]
# ## 7. Konvence
#
# - **Bezrozměrné jednotky všude.** Molekulární dynamika klade $\varepsilon = \sigma = m = k_B = 1$;
#   elektromagnetismus klade $1/4\pi\varepsilon_0 = 1$. Každé číslo má být blízko jedničky, aby
#   bylo to špatné vidět na první pohled.
# - **`rng = np.random.default_rng(seed)`**, nikdy staré funkce `np.random.*`. Výsledky jsou
#   reprodukovatelné; čísla vypsaná v odevzdaném sešitu jsou ta, která dostaneš.
# - **Grafy používají `use_style()`** z `cfphys.util`, aby každý obrázek ve sbírce vypadal
#   stejně.
# - **`refs/` je v `.gitignore`** — zhruba 1,6 GB přednáškových slidů, článků a knih, které
#   nejsou naše k šíření. Sešity citují cesty uvnitř; `references.md` říká, co která je a
#   odkud se vzaly materiály k PF2.

# %% [markdown]
# ## 8. Reference
#
# Dvě učebnice, ze kterých pochází většina teorie:
#
# - Scherer, *Computational Physics: Simulation of Classical and Quantum Systems*, 3. vyd.,
#   Springer 2017.
# - Stickler & Schachinger, *Basic Concepts in Computational Physics*, 2. vyd., Springer 2016.
#
# Materiály k předmětům, všechny v `refs/`:
#
# - Kuchařík, *Počítačová fyzika 2* — <http://kfe.fjfi.cvut.cz/~kucharik/edu/PF2/>
# - Klimo, *Počítačová fyzika 1* — 11 přednášek, 455 slidů, plus referenční kód
#
# `references.md` mapuje každý sešit na konkrétní kapitoly, slidy a články, které používá.
