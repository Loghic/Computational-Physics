# Worklist

English `00`-`27` are done (28 notebooks), plus `cpp/` and 41 files in `shared/cfphys/`.
Czech is done to `09` (10 notebooks). Per Loghi's redirect, all English notebooks come
first, then the Czech translations. What is left:

## Czech translations
- [ ] `10`-`27`. `check_parity.py` enforces identical
      filename sets, cell layouts and byte-identical code cells; only prose differs.
      Terminology comes from `refs/PF2/discr_cz.pdf` and `cfd_cz.pdf`, not invented. For
      `22`-`26` the Czech terms are in `refs/2025/lekce10.pptx` and `lekce11.pptx`, which
      are already in Czech (variogram, akvizicni funkce, preuceni, ...).

## Wave 8 — cell-centred hydrodynamics (done)
- [x] `27_cell_centred_hydro` + `shared/cfphys/hydro/cch.py`. Closes state-exam Q10, which
      asks for "staggered **a cell-centered**" and which `18` only half answered. Acoustic
      (Dukowicz) nodal solver, total-energy formulation, no artificial viscosity.
      Measured against `18` region by region: 0.9x at the shock (CCH wins), 7.1x in the
      rarefaction fan, 4.8x overall. Wired into `INDEX.md`, `references.md` and `18` §8.
- Not implemented, and the notebook says so: limited linear reconstruction before the nodal
  solve, which is what makes production CCH second order. Exercise 2 of `27`.
- The negative-internal-energy failure that total-energy formulations are known for did
  **not** reproduce in 1D, even at rho=1e-6 with u=+-20. `27` §7b reports that honestly
  rather than manufacturing it; it belongs to 2D and to less dissipative nodal solvers.

## Wave 7 — wiring (done)
- [x] `INDEX.md`: all 12 state-exam questions mapped, with per-question section pointers.
      Verified by script: every section reference resolves against the actual headings.
- [x] `references.md`: 00-26 covered. It is now a *map* of which `refs/` material each
      notebook draws on; the full citation list lives in each notebook's own §10 so the
      two cannot drift.
- [x] Cross-references: 48 sectioned notebook-to-notebook references, 144 distinct links,
      all resolve. Only `00` is uncited, which is right for an entry point.

## Open
- nothing blocking. The state-exam list is mapped in `INDEX.md` and every question has an
  answer.

## Later
- `23` needs torch and takes ~2.5 min to build; `26` is similar. If the full-tree build gets
  annoying, `build.py --no-exec` skips execution.
- Wave 6 deviated from the original roster, with Loghi's agreement: the plan had four
  notebooks and no `26`. `lekce10` has no genetic-algorithm content (that came from the
  pasted topic list, which is kept as `24`) but does cover SINDy, now `23` S8; `lekce11`
  runs well past kriging into Gaussian processes (`25`) and Bayesian optimisation (`26`).
- Still unused from `lekce10`: autoencoders / encoder-decoder, and transfer learning. Both
  are listed there as "several interesting concepts in physics" rather than taught, so they
  are a candidate appendix to `22` rather than notebooks.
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
