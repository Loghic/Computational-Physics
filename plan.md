# Worklist

Waves 0-2 are done: `00`-`06` in both languages (14 notebooks) plus `cpp/`, all building
clean. What is left:

## Wave 3 — particles
- [ ] `07_md_thermostats_rdf`, `08_monte_carlo_sampling`, `09_metropolis_markov`,
      `10_mc_transport`, `11_pic_tree_codes`

## Wave 4 — PDE discretisation
- [ ] `12_fdm`, `13_fvm`, `14_fem`, `15_fdtd_maxwell`

## Wave 5 — hydrodynamics (heaviest; ports the MATLAB codes in `refs/PF2/`)
- [ ] `16_euler_equations`, `17_unstructured_meshes`, `18_lagrangian_hydro`,
      `19_ale_remap`, `20_multimaterial`, `21_physics_models`

## Wave 6 — data-driven
- [ ] `22_neural_networks`, `23_pinns`, `24_genetic_expert`, `25_kriging_interpolation`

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
