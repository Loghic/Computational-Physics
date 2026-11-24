# %% [markdown]
# # 00 — Start here
#
# This is a code-first revision collection for computational physics: Czech and English,
# same content, built from Počítačová fyzika 1 and 2 at FJFI ČVUT and extended where it
# made sense.
#
# It is not a textbook and not a course. It is what is left after a course, arranged so that
# a method can be re-learned in twenty minutes by reading it and running it.

# %% [markdown]
# ## 1. The bargain
#
# Every method notebook makes the same promise:
#
# - **You can revise from it without the books open.** The theory sections are compressed,
#   but they are complete enough to reconstruct the method.
# - **Every claim is executable.** If a notebook says a scheme is second order, it measures
#   the order and prints the number. If the number had come out wrong, the notebook would
#   have been fixed — not the sentence.
# - **It shows you the failure, not just the success.** Every method notebook has a section
#   that deliberately breaks the method, because recognising a specific failure in your own
#   code later is worth more than another clean result.
# - **The references are real.** `references.md` maps every notebook to actual book sections,
#   lecture slides and papers that exist in `refs/`. Nothing is cited from memory.

# %% [markdown]
# ## 2. How a method notebook is laid out
#
# The same ten sections, in the same order, every time. Sections 1–5 and 10 are always
# present; 6–9 appear where they mean something.
#
# | § | What |
# |---|---|
# | 1 | Header — what the method is for, what to read first, what it feeds into |
# | 2 | Theory — equations, compressed, with a link back to the primer section you need |
# | 3 | The core algorithm, written out inline — the 10–30 lines that *are* the method |
# | 4 | A minimal runnable example |
# | 5 | Behaviour — the characteristic diagnostic plot |
# | 6 | Convergence or stability — the measured order, the CFL limit, the timestep scan |
# | 7 | **Failure modes** — the method, deliberately broken |
# | 8 | Cost and comparison — complexity, scaling, when you would pick something else |
# | 9 | Exercises — no solutions |
# | 10 | References |
#
# The primers (`01`–`03`) break this pattern: they walk through several concepts, each with
# the beats *what it means*, *the equation*, *the code*.

# %% [markdown]
# ## 3. Setup
#
# ```sh
# uv sync
# uv run python -m ipykernel install --prefix .venv --name python3
# uv run jupyter lab
# ```
#
# Notebook `23` (PINNs) additionally needs `uv sync --extra ml` for PyTorch. Nothing else
# does.
#
# `shared/` reaches the kernel through `PYTHONPATH`, set by `.env` (which VS Code reads) and
# by `build.py` itself. That is deliberate: `uv sync` does install `cfphys` as an editable
# package, but it does so via a `.pth` file that uv keeps marking hidden on macOS, and since
# Python 3.13 `site.py` silently skips hidden `.pth` files. If you ever see
# `ModuleNotFoundError: No module named 'cfphys'`, that is why.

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
# ## 4. Notebooks are generated — edit the sources
#
# Each notebook is written as a percent-format `.py` under `en/_src/` or `cs/_src/` and
# converted by `build.py`:
#
# ```sh
# uv run python build.py                     # rebuild and execute everything
# uv run python build.py en/_src/06_*.py     # just one
# uv run python build.py --no-exec           # convert without running
# uv run python check_parity.py              # are the two trees still identical?
# ```
#
# **Editing a `.ipynb` directly will be lost on the next build.** Edit the `_src/` file.
#
# This arrangement exists for two reasons: percent-format sources diff properly in git, and
# bilingual prose edits stay cheap. The committed `.ipynb` files carry their outputs, so
# they render correctly on GitHub without anyone running anything.

# %% [markdown]
# ## 5. The two trees and the one implementation
#
# ```
# shared/cfphys/     every implementation, exactly one copy
# en/_src/*.py  ->  en/*.ipynb      English prose
# cs/_src/*.py  ->  cs/*.ipynb      Czech prose
# ```
#
# `en/` and `cs/` differ **only** in their markdown. The code cells are byte-identical, and
# `check_parity.py` enforces that. A bug fixed in `cfphys` is fixed in both languages at
# once; a result that changes, changes in both.
#
# Identifiers, filenames and everything inside `cfphys` are English in both trees. Czech
# terminology in `cs/` follows Kuchařík's own Czech slides (`refs/PF2/discr_cz.pdf`,
# `cfd_cz.pdf`) rather than being invented.
#
# Method notebooks still print their core algorithm inline, so you can read the method
# without opening the package — and then assert that the inline copy matches the shared one.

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
# ## 6. The map
#
# | Part | Notebooks | What |
# |---|---|---|
# | **Primers** | `01` `02` `03` | the maths, mechanics and field theory the rest assumes |
# | **1 — Foundations** | `04` `05` | compiled vs interpreted, debugging and profiling; chaos |
# | **2 — Particles** | `06`–`11` | molecular dynamics, Monte Carlo, Metropolis, transport, PIC and tree codes |
# | **3 — PDE discretisation** | `12`–`15` | finite differences, finite volumes, finite elements, FDTD |
# | **4 — Hydrodynamics** | `16`–`21` | Euler equations, meshes, Lagrangian hydro, ALE, multi-material, physics models |
# | **5 — Data-driven** | `22`–`25` | neural networks, PINNs, genetic algorithms, kriging |
#
# `INDEX.md` gives the other view: exam topic → notebook.
#
# **If you are starting cold**, read `01`, then `02`, then `06`. That chain —
# Taylor expansion → Newton's laws → molecular dynamics — is the shortest path from
# "I can differentiate" to "I have simulated a liquid".
#
# **If you are here for the hydrodynamics**, read `01` §4–§6, then `03` §4 (the material
# derivative), then `16`. Section `03` §4 is the one that makes the Lagrangian/Eulerian
# distinction stop being arbitrary.

# %% [markdown]
# ## 7. Conventions
#
# - **Reduced units everywhere.** Molecular dynamics sets $\varepsilon = \sigma = m = k_B = 1$;
#   electromagnetism sets $1/4\pi\varepsilon_0 = 1$. Every number should sit near 1, so a
#   wrong one is visible at a glance.
# - **`rng = np.random.default_rng(seed)`**, never the legacy `np.random.*` functions.
#   Results are reproducible; the printed numbers in a committed notebook are the numbers
#   you will get.
# - **Plots use `use_style()`** from `cfphys.util` so every figure in the collection looks
#   the same.
# - **`refs/` is gitignored** — roughly 1.6 GB of lecture slides, papers and books that are
#   not ours to redistribute. The notebooks cite paths inside it; `references.md` says what
#   each one is and where the PF2 material came from.

# %% [markdown]
# ## 8. References
#
# The two textbooks behind most of the theory:
#
# - Scherer, *Computational Physics: Simulation of Classical and Quantum Systems*, 3rd ed.,
#   Springer 2017.
# - Stickler & Schachinger, *Basic Concepts in Computational Physics*, 2nd ed., Springer 2016.
#
# Course material, all in `refs/`:
#
# - Kuchařík, *Počítačová fyzika 2* — <http://kfe.fjfi.cvut.cz/~kucharik/edu/PF2/>
# - Klimo, *Počítačová fyzika 1* — 11 lectures, 455 slides, plus reference code
#
# `references.md` maps each notebook to the specific chapters, slides and papers it uses.
