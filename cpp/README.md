# C++

One program, three jobs: the benchmark target for notebook `04`, the profiling target, and
a deliberately broken variant for the debugger and sanitizer demonstrations.

| File | What |
|---|---|
| `lj_md.cpp` | Lennard-Jones MD, the same algorithm and units as `cfphys/md/` |
| `md_buggy.cpp` | the force loop with an off-by-one heap write and a leaked array |
| `CMakeLists.txt` | three targets: `lj_md`, `md_buggy`, `md_buggy_asan` |

## Build

```sh
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build
```

`cpp/build/` is gitignored. Notebook `04` runs both commands itself.

## Run

```sh
cpp/build/lj_md 5 500 bench      # n_side, steps, optional "bench" for timings
cpp/build/md_buggy               # prints plausible numbers, exits 0
cpp/build/md_buggy_asan          # AddressSanitizer reports the heap overflow
leaks --atExit -- cpp/build/md_buggy     # reports the leaked block
```

## Why the initial conditions look odd

`lj_md` starts from a cubic lattice and then displaces particle `p` in dimension `d` by
`0.05 * sin(3p + d)`. A perfect lattice has zero net force on every particle by symmetry, so
nothing would ever move; the displacement breaks that *reproducibly*, so the Python in
notebook `04` can apply the identical kick and the two implementations can be compared to
machine precision rather than statistically. They agree on the total energy after 500 steps
to about 1e-12.

## Profiling

Built with `-g -fno-omit-frame-pointer` so stacks resolve to source lines:

```sh
cpp/build/lj_md 12 600 bench & sleep 1 && /usr/bin/sample $! 2
```

Use the absolute path — a Python distribution shadows `sample` on this machine. macOS has
no `gprof`, `valgrind` or `gdb`; notebook `04` §9 maps the GNU names onto what does exist.
