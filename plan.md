# Worklist

English `00`-`21` are done (22 notebooks), plus `cpp/` and 32 modules in `shared/cfphys/`.
Czech is done to `09` (10 notebooks). Per Loghi's redirect, all English notebooks come
first, then the Czech translations. What is left:

## Wave 6 — data-driven (English)
- [ ] `22_neural_networks`, `23_pinns`, `24_genetic_expert`, `25_kriging_interpolation`

## Czech translations
- [ ] `10`-`21` (and `22`-`25` once wave 6 lands). `check_parity.py` enforces identical
      filename sets, cell layouts and byte-identical code cells; only prose differs.
      Terminology comes from `refs/PF2/discr_cz.pdf` and `cfd_cz.pdf`, not invented.

## Wave 7 — wiring
- [ ] Fill in `INDEX.md` and `references.md` for every notebook
- [ ] Check every cross-reference between notebooks actually resolves

## Open
- [ ] `INDEX.md` has no state-exam section yet — the 12-question list for "Metody počítačové
      fyziky" needs pasting in before it can be mapped.

## Later
- 1D Lagrangian hydrodynamics as a second C++ program (`refs/PF2/lagr_stag.m` is the
  reference). Pick up if `lj_md.cpp` turns out too small for the profiling demos.
- Meep as a real-world FDTD appendix to `15` (`refs/2025/lekce9.pptx`).
- Docker appendix for genuine `gdb` / `gprof` / `valgrind`, since macOS has none of them.
- A cell-list implementation in `cfphys/md/` if any notebook needs N beyond ~1000.
- A Boris pusher in `cfphys/particles/` for notebook `11`; `03` §3 uses a plain Verlet-style
  push and lands ~3% off the analytic E x B drift, which is fine there but not for PIC.
- A volume-change limit in `lagrangian_timestep` (`dt < C V / |du|`). The acoustic CFL alone
  does not cover strong artificial viscosity - notebook `18` §7b measures `q x 4` crashing at
  Courant 0.25 and surviving at 0.10 because of this. Left as exercise 1 of `18`.
- `mof_normal` costs ~80 offset solves per cell (a 72-point angular scan plus golden-section
  refinement), which is why notebook `20` caps the MOF comparison at 40x40. A Newton
  iteration on the centroid defect would bring it to single digits; exercise 4 of `20`.
- 2D versions of the hydro modules. Everything in `16`-`21` is 1D except the meshes in
  `mesh.py` and the interface reconstruction in `multimat.py`, which are 2D. A 2D staggered
  Lagrangian step would make `18`-`20` a single coherent code rather than three slices.
