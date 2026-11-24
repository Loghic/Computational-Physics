# %% [markdown]
# # 04 — Kompilované vs. interpretované a nástroje, které k tomu patří
#
# **K čemu to je.** Každý jiný sešit tady je napsaný v Pythonu a pro většinu z nich je to
# správná volba. Tenhle je o tom, jak poznat, kdy není, o kolik a co s tím. Taky je to místo,
# kde bydlí nástroje na ladění a profilování: `lldb`, AddressSanitizer, `leaks`, `sample` — a
# ta jména z GNU světa (`gdb`, `valgrind`, `gprof`), která používají materiály k PF2, ale
# macOS je nedodává.
#
# Dopravním prostředkem je celou dobu jeden program: Lennard-Jonesova molekulární dynamika ze
# sešitu `06`, napsaná v C++ v `cpp/lj_md.cpp`. Stejný algoritmus, stejné jednotky, stejné
# počáteční podmínky — takže se dá s Pythonem porovnat přímo, ne jen přibližně.
#
# **Předpoklady:** `06_md_potentials_verlet` (tenhle sešit benchmarkuje jeho silovou smyčku).
# **Navazuje na to:** `11` (kde se $\mathcal{O}(N^2)$ konečně stane neúnosným),
# `16`–`21` (produkční hydrodynamické kódy jsou kompilované a teď víš proč).

# %%
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from cfphys.md import cubic_lattice, lj_forces
from cfphys.util import observed_order, use_style

use_style()
ROOT = Path.cwd()

# %% [markdown]
# ## 2. Teorie: co ti „kompilované" vlastně koupí
#
# ### Dva modely vykonávání
#
# **Kompilovaný.** `clang++` přečte `lj_md.cpp` jednou, předem, a vyplivne strojové instrukce
# pro arm64. Zná každý typ, takže `a + b` na dvou `double`ech se stane jedinou instrukcí
# `fadd`. Umí držet hodnoty v registrech, rozvinout smyčky a vektorizovat. Procesor pak ty
# instrukce vykonává přímo.
#
# **Interpretovaný.** CPython přečte `a + b` a *pokaždé, když to běží*, zjistí typ `a`, zjistí
# typ `b`, odbaví to do správné `__add__`, alokuje na haldě nový `PyFloatObject` pro výsledek
# a upraví počty referencí. Ta aritmetika je jedna instrukce ze zhruba stovky.
#
# Ten poměr — řádově sto — je celý příběh. Není to tím, že by byl Python špatně napsaný; je to
# tím, že dynamicky typovaný interpret nemůže předem vědět, co `+` znamená.
#
# ### Proč numpy uniká
#
# `numpy` není rychlejší Python. Je to tenká pythonová vrstva nad kompilovanými céčkovými
# smyčkami. Když napíšeš `a + b` na dvou polích o milionu prvků, zaplatíš režii interpretu
# **jednou** a pak kompilovaná smyčka udělá milion sčítání. Z toho plyne pravidlo:
#
# > Režie interpretu se platí za *operaci*, ne za *prvek*. Zatlač smyčku dolů do pole.
#
# Pythonová smyčka přes prvky pole dostane to nejhorší z obou světů — režii interpretu *a*
# k tomu cenu numpy za každé volání. Tři implementace v §3 jsou přesně tohle spektrum.
#
# ### Co kompilátor spravit nemůže
#
# Jen konstanty. Algoritmus $\mathcal{O}(N^2)$ v C++ pořád prohraje s algoritmem
# $\mathcal{O}(N \log N)$ v Pythonu, jakmile je $N$ dost velké — sešit `11` je přesně o tomhle
# přechodu. Sáhni po lepším algoritmu dřív než po rychlejším jazyce.

# %% [markdown]
# ## 3. Tentýž algoritmus třemi způsoby
#
# Všechny tři počítají Lennard-Jonesovy síly na téže konfiguraci se stejným cutoffem a stejnou
# konvencí nejbližšího obrazu. Jediný rozdíl je v tom, kde bydlí smyčka.

# %%
def lj_forces_pure_python(pos, box, rcut=2.5):
    """Explicit loops over pairs. Every operation pays full interpreter overhead."""
    n = len(pos)
    force = [[0.0, 0.0, 0.0] for _ in range(n)]
    rc2 = rcut * rcut
    for i in range(n):
        for j in range(i + 1, n):
            r2 = 0.0
            dr = [0.0, 0.0, 0.0]
            for d in range(3):
                x = pos[i][d] - pos[j][d]
                x -= box * round(x / box)
                dr[d] = x
                r2 += x * x
            if r2 >= rc2 or r2 == 0.0:
                continue
            inv2 = 1.0 / r2
            inv6 = inv2 * inv2 * inv2
            coef = 24.0 * inv2 * inv6 * (2.0 * inv6 - 1.0)
            for d in range(3):
                force[i][d] += coef * dr[d]
                force[j][d] -= coef * dr[d]
    return force


# the numpy version is cfphys.md.lj_forces, which builds the whole (N, N, 3) pair tensor
# at once and lets compiled loops do the work; the C++ version is cpp/lj_md.cpp.
print(lj_forces.__module__, "->", lj_forces.__doc__.splitlines()[0])

# %% [markdown]
# ## 4. Build a spuštění C++
#
# Build řídí CMake. Tři cíle: `lj_md` (optimalizovaný, s ladicími symboly a frame pointery, aby
# profiler uměl projít zásobník), `md_buggy` (cvičení na ladění) a `md_buggy_asan` (tentýž
# zdroj pod AddressSanitizerem).

# %%
def run(cmd, **kw):
    """Run a command, returning (returncode, combined output)."""
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, **kw)
    return p.returncode, (p.stdout + p.stderr)


have_cmake = shutil.which("cmake") is not None
have_clang = shutil.which("clang++") is not None
print(f"cmake   {'found' if have_cmake else 'MISSING'}")
print(f"clang++ {'found' if have_clang else 'MISSING'}")

rc, out = run(["cmake", "-S", "cpp", "-B", "cpp/build", "-DCMAKE_BUILD_TYPE=Release"])
assert rc == 0, out
rc, out = run(["cmake", "--build", "cpp/build"])
assert rc == 0, out
print("\nbuilt:", ", ".join(sorted(p.name for p in (ROOT / "cpp/build").glob("*")
                                   if p.is_file() and os.access(p, os.X_OK))))

# %%
def parse_output(text):
    """Turn the program's `key   value` lines into a dict of floats."""
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


rc, out = run(["cpp/build/lj_md", "5", "500", "bench"])
cpp_result = parse_output(out)
print(out.strip())

# %% [markdown]
# ## 5. Shodnou se?
#
# Benchmark, který porovnává dva programy počítající *něco jiného*, je k ničemu. Než začneš
# cokoli měřit, ověř, že C++ a Python vyrábějí stejnou trajektorii. Startují ze stejné mřížky
# se stejným deterministickým posunem, takže po 500 krocích by se celková energie měla shodovat
# skoro na strojovou přesnost.

# %%
from cfphys.md import run as md_run

n_side, density, dt, steps = 5, 0.8, 0.004, 500
pos, box = cubic_lattice(n_side, density)
idx = np.arange(len(pos))[:, None]
dim = np.arange(3)[None, :]
pos = pos + 0.05 * np.sin(3.0 * idx + dim)          # the same kick lj_md.cpp applies

_, _, hist = md_run(pos, np.zeros_like(pos), dt, steps,
                    lambda p: lj_forces(p, box), sample_every=steps)

print(f"{'':14s}{'C++':>22s}{'Python/numpy':>22s}")
for key, py in (("box", box), ("energy_start", hist["total"][0]),
                ("energy_final", hist["total"][-1])):
    print(f"{key:14s}{cpp_result[key]:22.12f}{py:22.12f}")
print(f"\nfinal-energy difference: {abs(cpp_result['energy_final'] - hist['total'][-1]):.2e}")

# %% [markdown]
# Shoda asi na $10^{-12}$ — obě implementace dělají tutéž aritmetiku v jiném pořadí a sčítání
# v plovoucí řádové čárce není asociativní, takže blíž už to nejde. Teď má to měření smysl.

# %% [markdown]
# ## 6. Benchmark
#
# Změř jedno vyhodnocení sil v každé implementaci. Čistý Python je dost pomalý na to, aby
# dostal míň opakování.

# %%
def time_it(fn, repeats):
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - t0) / repeats


pos_list = pos.tolist()                                   # pure Python wants lists
t_pure = time_it(lambda: lj_forces_pure_python(pos_list, box), 3)
t_numpy = time_it(lambda: lj_forces(pos, box), 100)
t_cpp = cpp_result["seconds_force"]

labels = ["pure Python", "numpy", "C++ (-O2)"]
times = np.array([t_pure, t_numpy, t_cpp])

fig, ax = plt.subplots()
bars = ax.barh(labels, times, color=["C3", "C0", "C2"])
ax.set(xscale="log", xlabel="seconds per force evaluation",
       title=f"One Lennard-Jones force evaluation, N = {len(pos)}")
for bar, t in zip(bars, times):
    ax.text(t * 1.25, bar.get_y() + bar.get_height() / 2, f"{t * 1e6:,.0f} µs", va="center")
ax.set_xlim(times.min() / 3, times.max() * 12)
plt.show()

for label, t in zip(labels, times):
    print(f"{label:14s}{t * 1e6:10.1f} µs   {t_pure / t:7.1f}x pure Python")
print(f"\nnumpy -> C++ is a further {t_numpy / t_cpp:.1f}x")

# %% [markdown]
# Zhruba **95×** od konce ke konci, rozdělené na dva zhruba stejné faktory v logaritmickém
# měřítku: numpy koupí řád oproti čistému Pythonu a C++ koupí dalších desetinásobek oproti
# numpy. Ten první faktor sedí s režií interpretu na operaci odhadnutou v §2 — s tou stovkou
# instrukcí, kterou CPython potřebuje na jedno sčítání.
#
# Zajímavá je ta prostřední část. `numpy` získá zpátky polovinu mezery výměnou za nic jiného
# než přepis do polí, a proto je zbytek téhle sbírky v numpy a ne v C++. Zbývající faktor je
# skutečný, ale málokdy stojí za náklady na údržbu, a pochází z toho, že numpy alokuje celý
# tenzor dvojic $(N, N, 3)$, zatímco C++ drží tři doubly v registrech.
#
# Tahle paměťová cena je zároveň numpyho problém se škálováním: při $N = 10^4$ má tenzor dvojic
# $10^8 \times 3 \times 8$ bajtů — 2,4 GB. C++ verze spotřebuje pár kilobajtů. Vektorizace mění
# paměť za rychlost a té první ti jednou dojde.

# %% [markdown]
# ## 7. Způsoby selhání — ladění programu, který vypadá v pořádku
#
# `cpp/md_buggy.cpp` je ta silová smyčka se dvěma zasazenými chybami, obě vybrané proto, že se
# **neohlásí**:
#
# 1. zápis o jedna za konec pole na haldě (`i <= n` místo `i < n`),
# 2. pole alokované přes `new[]` a nikdy neuvolněné.
#
# Zkompilované normálně to vypíše věrohodná čísla a skončí s nulou.

# %%
rc, out = run(["cpp/build/md_buggy"])
print(f"exit code {rc}\n{out.strip()}")

# %% [markdown]
# Podívej se na `net_force`: asi $10^{-15}$, přesně jak žádá Newtonův třetí zákon. Každá
# diagnostika, po které by fyzik sáhl, říká, že je tenhle program správně. Přitom při každém
# volání zapisuje za konec alokace na haldě.
#
# ### AddressSanitizer to najde okamžitě
#
# ASan je instrumentace kompilátoru (`-fsanitize=address`), ne externí nástroj: obloží každou
# alokaci otrávenými „červenými zónami" a kontroluje každý přístup do paměti. Zhruba 2× pomalejší
# a mění tichou korupci v okamžitou, lokalizovanou chybu.

# %%
rc, out = run(["cpp/build/md_buggy_asan"])
important = [ln for ln in out.splitlines()
             if re.search(r"ERROR|WRITE of size|md_buggy\.cpp:|SUMMARY|located", ln)]
print(f"exit code {rc}\n")
print("\n".join(important[:9]))

# %% [markdown]
# Pojmenuje chybu (`heap-buffer-overflow`), operaci (`WRITE of size 8`), řádek, který to
# udělal, **a** řádek, kde se ta paměť alokovala. To poslední je to, co mění dvouhodinový hon
# na dvouminutovou opravu.
#
# ### `leaks` najde tu druhou
#
# Únik je pro ASan na macOS neviditelný (LeakSanitizer tam není zapnutý), ale `leaks` — systémový
# nástroj, žádná rekompilace — ho chytí.

# %%
rc, out = run(["leaks", "--atExit", "--", "cpp/build/md_buggy"])
for line in out.splitlines():
    if re.search(r"\d+ leaks? for|nodes malloced|ROOT LEAK", line) and "libLeaks" not in line:
        print(line.strip())

print(f"\nthe leaked block is {len(pos)} particles x 3 components x 8 bytes "
      f"= {len(pos) * 3 * 8} bytes, rounded up by the allocator")

# %% [markdown]
# ### Interaktivní ladění pomocí `lldb`
#
# Na krokování kódu, spíš než na chytání chyb v paměti, dodává macOS `lldb`. Sezení pro tuhle
# chybu by vypadalo takhle:
#
# ```
# lldb cpp/build/md_buggy
# (lldb) breakpoint set --file md_buggy.cpp --line 27
# (lldb) run
# (lldb) frame variable i n             # i dosáhne n, což je o jedna moc
# (lldb) watchpoint set expression -- force + n * 3
# (lldb) continue
# ```
#
# `lldb` se tu nespouští, protože potřebuje terminál, ale ty příkazy nahoře jsou celé sezení.
# §9 je mapuje na příkazy `gdb` používané v materiálech k PF2.

# %% [markdown]
# ## 8. Profilování: najít horkou smyčku
#
# První pravidlo optimalizace je, že se mýlíš v tom, kam jde čas. Měř.
#
# macOS nemá `gprof`, ale má `sample`, který se připojí k běžícímu procesu a na časovač
# zaznamenává zásobníky volání. Žádná rekompilace, žádná instrumentace — a protože je `lj_md`
# přeložený s `-g -fno-omit-frame-pointer`, zásobníky se rozloží až na řádky zdrojáku.
#
# **Past na tomhle stroji:** jedna pythonová distribuce si dala skript jménem `sample` dřív
# v `PATH` než systémový nástroj. Vždycky používej absolutní cestu `/usr/bin/sample`.

# %%
print("which sample ->", shutil.which("sample"))
print("the one we want ->", "/usr/bin/sample", Path("/usr/bin/sample").exists())

proc = subprocess.Popen(["cpp/build/lj_md", "12", "600", "bench"], cwd=ROOT,
                        stdout=subprocess.PIPE, text=True)
time.sleep(1.0)
rc, _ = run(["/usr/bin/sample", str(proc.pid), "2", "-f", "/tmp/cfphys_sample.txt"])
proc.wait()

hot = []
for line in Path("/tmp/cfphys_sample.txt").read_text().splitlines():
    m = re.search(r"^\s*(\d+)\s+.*?(\w+)\s*\(.*?\).*?lj_md\.cpp:(\d+)", line)
    if m and int(m.group(1)) > 1 and int(m.group(3)) > 0:
        hot.append((int(m.group(1)), m.group(2), int(m.group(3))))

total = max((c for c, _, _ in hot), default=1)
print(f"\n{'samples':>8}  {'share':>6}  function / source line")
for count, func, line_no in hot[:8]:
    print(f"{count:>8}  {count / total:>5.0%}  {func} — lj_md.cpp:{line_no}")

# %% [markdown]
# Každý vzorek padne dovnitř `compute_forces` a čísla řádků ukazují na vnitřní výpočet
# vzdálenosti a na koeficient síly. To je správná odpověď: integrátor, inicializace i I/O jsou
# proti tomu zadarmo.
#
# **Co bys dělal dál**, v pořadí výnosnosti:
#
# 1. **Změň algoritmus.** Buňkový seznam z tohohle udělá $\mathcal{O}(N)$. S tím se nic, co
#    udělá kompilátor, neměří.
# 2. **Uber práci na dvojici.** `nearbyint` na každé složce je volání funkce; zabalení souřadnic
#    do krabice jednou za krok ho z vnitřní smyčky odstraní.
# 3. **Pomoz vektorizátoru.** Rozložení struktura-polí (`x[]`, `y[]`, `z[]` místo proloženého)
#    dovolí kompilátoru použít NEON lajny.
# 4. **Teprve potom** sáhni po vláknech nebo dalších přepínačích kompilátoru.

# %% [markdown]
# ## 9. Sylabus používá GNU názvy; macOS dodává jiné nástroje
#
# Materiály k PF2 (`refs/PF2/intro.pdf`) jmenují `gdb`, `gprof` a `valgrind`. Žádný z nich
# s macOS nepřichází a `gdb` je na Apple Siliconu obzvlášť nepříjemný, protože potřebuje
# podpis kódu, aby mohl převzít kontrolu nad procesem. Nativní ekvivalenty nejsou horší — ASan
# je podstatně lepší než Memcheck — ale jmenují se jinak.
#
# | Úkol | GNU / Linux (sylabus) | macOS (co běží tady) |
# |---|---|---|
# | Interaktivní debugger | `gdb ./prog` | `lldb ./prog` |
# | Breakpoint na řádku | `break file.c:27` | `breakpoint set --file file.cpp --line 27` |
# | Run / continue / step | `run`, `continue`, `step` | stejné |
# | Vypsat proměnnou | `print x` | `frame variable x`, nebo `p x` |
# | Backtrace | `bt` | `bt` |
# | Hlídat místo v paměti | `watch *addr` | `watchpoint set expression -- addr` |
# | Chyby v paměti | `valgrind --tool=memcheck` | `-fsanitize=address` při překladu |
# | Detekce úniků | `valgrind --leak-check=full` | `leaks --atExit -- ./prog` |
# | Nedefinované chování | (nepokryto) | `-fsanitize=undefined` |
# | Profilování | `gcc -pg` a pak `gprof` | `/usr/bin/sample <pid>` |
# | Čítače cache / skoků | `perf stat` | `xcrun xctrace` (potřebuje plné Xcode) |
#
# Dva rozdíly, které stojí za pochopení spíš než za zapamatování:
#
# - **Valgrind pouští nezměněnou binárku pod emulací; sanitizery se zakompilují dovnitř.**
#   Valgrind nepotřebuje rebuild, ale je 20–50× pomalejší. ASan rebuild potřebuje, ale je asi
#   2× pomalejší a chytí přetečení na zásobníku a v globálech, které Memcheck vidět nemůže.
# - **`gprof` instrumentuje; `sample` pozoruje.** `gprof` potřebuje `-pg` a dá přesné počty
#   volání. `sample` se připojí k čemukoli, co už běží, a dá statistický obrázek. Na hledání
#   horké smyčky statistický obrázek stačí a obvykle je i poctivější — instrumentace ruší to,
#   co měří.
#
# ### Když potřebuješ skutečné GNU nástroje
#
# Linuxový kontejner ti na tomhle hardwaru dá pravý `gdb`, `gprof` i `valgrind`:
#
# ```sh
# docker run --rm -it -v "$PWD":/work -w /work --platform linux/arm64 \
#   ubuntu:24.04 bash -c \
#   'apt-get update -qq && apt-get install -y -qq g++ gdb valgrind cmake >/dev/null &&
#    cmake -S cpp -B /tmp/b && cmake --build /tmp/b &&
#    valgrind --leak-check=full /tmp/b/md_buggy'
# ```
#
# Stojí za to si to jednou projít, aby se slovník ze sylabu přichytil na něco, co jsi doopravdy
# spustil. Nestojí za to to dělat rutinně — nativní nástroje odpovídají na tytéž otázky rychleji.

# %% [markdown]
# ## 10. Cvičení
#
# 1. Přepiš `lj_forces_pure_python` tak, aby neměl vnitřní smyčky `for d in range(3)` — vypiš
#    tři složky explicitně. Kolik ti to samo o sobě koupí? Co ti ta odpověď říká o tom, kde se
#    režie interpretu doopravdy hromadí?
# 2. Benchmark v §6 použil jediné $N$. Zopakuj ho pro $N = 64 \dots 1000$ a vynes všechny tři
#    implementace. Zůstanou křivky rovnoběžné? Pokud se směrnice numpy liší od C++, vysvětli to
#    pomocí tenzoru dvojic $(N, N, 3)$.
# 3. Oprav obě chyby v `md_buggy.cpp` a ověř, že `md_buggy_asan` proběhne čistě a `leaks` hlásí
#    nulu. Pak zasaď *jinou* chybu — čtení neinicializované paměti — a zjisti, který nástroj ji
#    chytí. (Nápověda: ASan ne. Zkus `-fsanitize=memory` na Linuxu, nebo se zamysli, proč je to
#    těžké.)
# 4. Aplikuj optimalizaci 2 z §8: zabal souřadnice do krabice jednou za krok a vyhoď
#    `nearbyint` z vnitřní smyčky. Změř zrychlení a ověř, že energie pořád sedí s Pythonem na
#    $10^{-12}$ — optimalizace, která změní výsledek, je chyba.
#
# ## 11. Reference
#
# - Sylabus Kuchaříkovy *Počítačové fyziky 2* (`refs/PF2/intro.pdf`) — položky „Code debugging
#   and profiling, gdb and gprof tools" a „Detection of memory leaks and incorrect memory
#   access, valgrind" jsou to, co tenhle sešit pokrývá.
# - Kuchařík, *Computational Fluid Dynamics* (`refs/PF2/cfd.pdf`) — začíná sekcí
#   „Programming Languages", tedy rozlišením kompilované/interpretované z §2.
# - <http://kfe.fjfi.cvut.cz/~kucharik/edu/UNIX/> — materiály k UNIXu, včetně `docs/val.c`,
#   ukázky pro valgrind, kterou tady nahrazuje `md_buggy.cpp`.
# - *An Introduction to GCC* (odkazovaná ze stránky UNIX kurzu) — překlad, linkování a přepínače.
# - Zdroje v tomhle repozitáři: `cpp/lj_md.cpp`, `cpp/md_buggy.cpp`, `cpp/CMakeLists.txt`.
