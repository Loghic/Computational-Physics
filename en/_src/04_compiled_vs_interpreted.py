# %% [markdown]
# # 04 — Compiled vs interpreted, and the tools that go with it
#
# **What this is for.** Every other notebook here is written in Python, and for most of them
# that is the right choice. This one is about knowing when it is not, by how much, and what
# you do about it. It is also where the debugging and profiling tools live: `lldb`,
# AddressSanitizer, `leaks`, `sample` — and the GNU names (`gdb`, `valgrind`, `gprof`) that
# the PF2 syllabus uses but macOS does not ship.
#
# The vehicle throughout is one program: the Lennard-Jones molecular dynamics of notebook
# `06`, written in C++ in `cpp/lj_md.cpp`. The same algorithm, same units, same initial
# conditions — so it can be compared against the Python directly rather than approximately.
#
# **Read before:** `06_md_potentials_verlet` (this benchmarks its force loop).
# **Feeds into:** `11` (where $\mathcal{O}(N^2)$ finally becomes unaffordable),
# `16`–`21` (production hydrodynamics codes are compiled, and now you know why).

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
# ## 2. Theory: what "compiled" actually buys you
#
# ### The two execution models
#
# **Compiled.** `clang++` reads `lj_md.cpp` once, ahead of time, and emits arm64 machine
# instructions. It knows every type, so `a + b` on two `double`s becomes a single `fadd`
# instruction. It can keep values in registers, unroll loops, and vectorise. The CPU then
# executes those instructions directly.
#
# **Interpreted.** CPython reads `a + b` and, *every single time it runs*, looks up the type
# of `a`, looks up the type of `b`, dispatches to the right `__add__`, allocates a new
# `PyFloatObject` on the heap for the result, and adjusts reference counts. The arithmetic
# is one instruction out of roughly a hundred.
#
# That ratio — a hundred-ish — is the whole story. It is not that Python is badly written;
# it is that a dynamically typed interpreter cannot know in advance what `+` means.
#
# ### Why numpy escapes it
#
# `numpy` is not faster Python. It is a thin Python layer over compiled C loops. When you
# write `a + b` on two arrays of a million elements, you pay the interpreter overhead
# **once** and then a compiled loop does a million additions. The rule that follows:
#
# > Interpreter overhead is paid per *operation*, not per *element*. Push the loop down into
# > the array.
#
# A Python loop over array elements gets the worst of both worlds — interpreter overhead
# *and* numpy's per-call cost. The three implementations in §3 are exactly this spectrum.
#
# ### What the compiler cannot fix
#
# Constant factors only. An $\mathcal{O}(N^2)$ algorithm in C++ still loses to an
# $\mathcal{O}(N \log N)$ algorithm in Python once $N$ is large enough — notebook `11` is
# about precisely that crossover. Reach for a better algorithm before a faster language.

# %% [markdown]
# ## 3. The same algorithm, three ways
#
# All three compute Lennard-Jones forces on the same configuration with the same cutoff and
# the same minimum-image convention. The only difference is where the loop lives.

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
# ## 4. Building and running the C++
#
# CMake drives the build. Three targets: `lj_md` (optimised, with debug symbols and frame
# pointers so the profiler can walk the stack), `md_buggy` (the debugging exercise), and
# `md_buggy_asan` (the same source under AddressSanitizer).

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
# ## 5. Do they agree?
#
# A benchmark that compares two programs computing *different* things is worthless. Before
# timing anything, check that the C++ and the Python produce the same trajectory. They start
# from the same lattice with the same deterministic displacement, so after 500 steps the
# total energy should match to near machine precision.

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
# Agreement to about $10^{-12}$ — the two implementations are doing the same arithmetic in a
# different order, and floating-point addition is not associative, so that is as close as it
# gets. Now the timing means something.

# %% [markdown]
# ## 6. The benchmark
#
# Time one force evaluation in each implementation. Pure Python is slow enough that it gets
# fewer repeats.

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
About **95x** end to end, split into two roughly equal factors on a log scale: numpy buys
# an order of magnitude over pure Python, and C++ buys another ten-fold over numpy. That
# first factor matches the per-operation interpreter overhead estimated in §2 — the
# hundred-ish instructions it takes CPython to do one addition.
#
# The interesting part is the middle. `numpy` recovers half the gap in exchange for nothing
# but a rewrite in array form, which is why the rest of this collection is numpy and not
# C++. The remaining factor is real but rarely worth the maintenance cost, and it comes from
# numpy allocating the full $(N, N, 3)$ pair tensor where C++ keeps three doubles in
# registers.
#
# That memory cost is also numpy's scaling problem: at $N = 10^4$ the pair tensor is
# $10^8 \times 3 \times 8$ bytes — 2.4 GB. The C++ version uses a few kilobytes. Vectorising
# trades memory for speed, and eventually you run out of the former.

# %% [markdown]
# ## 7. Failure modes — debugging a program that looks fine
#
# `cpp/md_buggy.cpp` is the force loop with two planted bugs, both chosen because they do
# **not** announce themselves:
#
# 1. an off-by-one heap write (`i <= n` instead of `i < n`),
# 2. an array allocated with `new[]` and never freed.
#
# Compiled normally, it prints plausible numbers and exits 0.

# %%
rc, out = run(["cpp/build/md_buggy"])
print(f"exit code {rc}\n{out.strip()}")

# %% [markdown]
# Look at `net_force`: about $10^{-15}$, exactly as Newton's third law demands. Every
# diagnostic a physicist would reach for says this program is correct. It is writing past
# the end of a heap allocation on every call.
#
# ### AddressSanitizer finds it immediately
#
# ASan is a compiler instrumentation (`-fsanitize=address`), not an external tool: it pads
# every allocation with poisoned "redzones" and checks each memory access. Roughly 2x
# slower, and it turns silent corruption into an immediate, located error.

# %%
rc, out = run(["cpp/build/md_buggy_asan"])
important = [ln for ln in out.splitlines()
             if re.search(r"ERROR|WRITE of size|md_buggy\.cpp:|SUMMARY|located", ln)]
print(f"exit code {rc}\n")
print("\n".join(important[:9]))

# %% [markdown]
# It names the bug (`heap-buffer-overflow`), the operation (`WRITE of size 8`), the line
# that did it, **and** the line where the memory was allocated. That last one is what turns
# a two-hour hunt into a two-minute fix.
#
# ### `leaks` finds the other one
#
# The leak is invisible to ASan on macOS (LeakSanitizer is not enabled there), but `leaks`
# — a system tool, no recompilation needed — catches it.

# %%
rc, out = run(["leaks", "--atExit", "--", "cpp/build/md_buggy"])
for line in out.splitlines():
    if re.search(r"\d+ leaks? for|nodes malloced|ROOT LEAK", line) and "libLeaks" not in line:
        print(line.strip())

print(f"\nthe leaked block is {len(pos)} particles x 3 components x 8 bytes "
      f"= {len(pos) * 3 * 8} bytes, rounded up by the allocator")

# %% [markdown]
# ### Interactive debugging with `lldb`
#
# For stepping through code rather than catching memory errors, macOS ships `lldb`. The
# session for this bug would be:
#
# ```
# lldb cpp/build/md_buggy
# (lldb) breakpoint set --file md_buggy.cpp --line 27
# (lldb) run
# (lldb) frame variable i n             # i reaches n, which is one too far
# (lldb) watchpoint set expression -- force + n * 3
# (lldb) continue
# ```
#
# `lldb` is not run here because it needs a terminal, but the commands above are the whole
# session. §9 maps them onto the `gdb` commands used in the PF2 materials.

# %% [markdown]
# ## 8. Profiling: finding the hot loop
#
# The first rule of optimisation is that you are wrong about where the time goes. Measure.
#
# macOS has no `gprof`, but it has `sample`, which attaches to a running process and records
# stack traces on a timer. No recompilation, no instrumentation — and because `lj_md` is
# built with `-g -fno-omit-frame-pointer`, the stacks resolve to source lines.
#
# **A trap on this machine:** a Python distribution has put a script called `sample` earlier
# on `PATH` than the system tool. Always use the absolute path `/usr/bin/sample`.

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
# Every sample lands inside `compute_forces`, and the line numbers point at the inner
# distance calculation and the force coefficient. That is the correct answer: the
# integrator, the initialisation and the I/O are all free by comparison.
#
# **What you would do next**, in order of payoff:
#
# 1. **Change the algorithm.** A cell list makes this $\mathcal{O}(N)$. Nothing a compiler
#    does competes with that.
# 2. **Reduce work per pair.** `nearbyint` on every component is a function call; wrapping
#    coordinates into the box once per step removes it.
# 3. **Help the vectoriser.** A structure-of-arrays layout (`x[]`, `y[]`, `z[]` instead of
#    interleaved) lets the compiler use NEON lanes.
# 4. **Only then** reach for threads or more compiler flags.

# %% [markdown]
# ## 9. The syllabus uses GNU names; macOS ships different tools
#
# The PF2 materials (`refs/PF2/intro.pdf`) list `gdb`, `gprof` and `valgrind`. None ships
# with macOS, and `gdb` in particular is painful to use on Apple Silicon because it needs
# code-signing to take control of a process. The native equivalents are not worse — ASan is
# considerably better than Memcheck — but the names differ.
#
# | Task | GNU / Linux (syllabus) | macOS (what runs here) |
# |---|---|---|
# | Interactive debugger | `gdb ./prog` | `lldb ./prog` |
# | Breakpoint at a line | `break file.c:27` | `breakpoint set --file file.cpp --line 27` |
# | Run / continue / step | `run`, `continue`, `step` | identical |
# | Show a variable | `print x` | `frame variable x`, or `p x` |
# | Backtrace | `bt` | `bt` |
# | Watch a memory location | `watch *addr` | `watchpoint set expression -- addr` |
# | Memory errors | `valgrind --tool=memcheck` | `-fsanitize=address` at compile time |
# | Leak detection | `valgrind --leak-check=full` | `leaks --atExit -- ./prog` |
# | Undefined behaviour | (not covered) | `-fsanitize=undefined` |
# | Profiling | `gcc -pg` then `gprof` | `/usr/bin/sample <pid>` |
# | Cache / branch counters | `perf stat` | `xcrun xctrace` (needs full Xcode) |
#
# Two differences worth knowing rather than memorising:
#
# - **Valgrind runs an unmodified binary under emulation; sanitizers are compiled in.**
#   Valgrind needs no rebuild but is 20–50x slower. ASan needs a rebuild but is ~2x slower
#   and catches stack and global overflows that Memcheck cannot see.
# - **`gprof` instruments; `sample` observes.** `gprof` needs `-pg` and gives exact call
#   counts. `sample` attaches to anything already running and gives a statistical picture.
#   For finding a hot loop the statistical picture is enough, and usually more honest —
#   instrumentation perturbs what it measures.
#
# ### If you need the real GNU tools
#
# A Linux container gets you genuine `gdb`, `gprof` and `valgrind` on this hardware:
#
# ```sh
# docker run --rm -it -v "$PWD":/work -w /work --platform linux/arm64 \
#   ubuntu:24.04 bash -c \
#   'apt-get update -qq && apt-get install -y -qq g++ gdb valgrind cmake >/dev/null &&
#    cmake -S cpp -B /tmp/b && cmake --build /tmp/b &&
#    valgrind --leak-check=full /tmp/b/md_buggy'
# ```
#
# Worth doing once, so the syllabus vocabulary attaches to something you have actually run.
# Not worth doing routinely — the native tools answer the same questions faster.

# %% [markdown]
# ## 10. Exercises
#
# 1. Rewrite `lj_forces_pure_python` to avoid the inner `for d in range(3)` loops by writing
#    the three components out explicitly. How much does that alone buy? What does the answer
#    tell you about where interpreter overhead actually accumulates?
# 2. The §6 benchmark used a single $N$. Repeat it across $N = 64 \dots 1000$ and plot all
#    three implementations. Do the curves stay parallel? If numpy's slope differs from C++'s,
#    explain it in terms of the $(N, N, 3)$ pair tensor.
# 3. Fix both bugs in `md_buggy.cpp` and confirm that `md_buggy_asan` runs clean and `leaks`
#    reports zero. Then plant a *different* bug — read uninitialised memory — and find out
#    which tool catches it. (Hint: not ASan. Try `-fsanitize=memory` on Linux, or think
#    about why it is hard.)
# 4. Apply optimisation 2 from §8: wrap coordinates into the box once per step and drop
#    `nearbyint` from the inner loop. Measure the speed-up, and verify the energy still
#    matches Python to $10^{-12}$ — an optimisation that changes the answer is a bug.
#
# ## 11. References
#
# - Kuchařík, *Počítačová fyzika 2* syllabus (`refs/PF2/intro.pdf`) — "Code debugging and
#   profiling, gdb and gprof tools" and "Detection of memory leaks and incorrect memory
#   access, valgrind" are the items this notebook covers.
# - Kuchařík, *Computational Fluid Dynamics* (`refs/PF2/cfd.pdf`) — opens with
#   "Programming Languages", the compiled/interpreted distinction of §2.
# - <http://kfe.fjfi.cvut.cz/~kucharik/edu/UNIX/> — the UNIX course materials, including
#   `docs/val.c`, the valgrind demonstration this notebook's `md_buggy.cpp` replaces.
# - *An Introduction to GCC* (linked from the UNIX course page) — compilation, linking and
#   build flags.
# - Source in this repository: `cpp/lj_md.cpp`, `cpp/md_buggy.cpp`, `cpp/CMakeLists.txt`.
