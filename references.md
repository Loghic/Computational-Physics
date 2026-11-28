# References

What each notebook is actually built from. Everything here is a source I have read or that
sits in `refs/` — nothing is cited from memory.

## The two textbooks

- **Scherer**, *Computational Physics: Simulation of Classical and Quantum Systems*,
  3rd ed., Springer 2017.
- **Stickler & Schachinger**, *Basic Concepts in Computational Physics*, 2nd ed.,
  Springer 2016.

## Course material in `refs/`

| Path | What |
|---|---|
| `refs/PF2/main.pdf` | Kuchařík, *Fluid Simulations of Laser-Produced Plasmas*, 73 pp — Euler equations, ALE, staggered compatible Lagrangian scheme, rezoning, remap, heat conductivity, laser absorption |
| `refs/PF2/discr.pdf`, `discr_cz.pdf` | *Equation discretization* / *Diskretizace rovnic*, 29 pp — FDM, FVM, weighted residuals, FEM. The Czech version is the source of Czech terminology throughout `cs/` |
| `refs/PF2/cfd.pdf`, `cfd_cz.pdf` | *Computational Fluid Dynamics*, 35 pp |
| `refs/PF2/unstruct.pdf` | *Unstructured mesh representation*, 4 pp — connectivity arrays, MSTK |
| `refs/PF2/intro.pdf` | PF2 syllabus |
| `refs/PF2/*.m` | Kuchařík's MATLAB reference codes — `eul.m`, `lagr_stag.m`, `rezone.m`, `remap.m`, `reconstruct.m` |
| `refs/2025/lekce1–11.pptx` | Klimo, *Počítačová fyzika 1*, 455 slides |
| `refs/2025/Priklady/` | CF1 reference code — `LJMD.ipynb`, `Verlet.ipynb`, `Euler.ipynb`, `Gear.ipynb`, `mcint.ipynb`, `FDTD/`, `PIC/`, `FEM/`, `Metropolis/`, `Ising/`, `MC transport/` |
| `refs/Literatura/` | MD and Monte Carlo literature, plus `Computational Electromagnetics.tar` |
| `refs/PIC and tree code/` | PIC papers (Lapenta) and Barnes–Hut / treecode papers |

Original source of the PF2 material: <http://kfe.fjfi.cvut.cz/~kucharik/edu/PF2/>

## Per notebook

This table is a **map**: which of the material above each notebook draws on. The full
citation list for a notebook — papers, page numbers, book sections — is its own §10, which
is where that detail is maintained. Nothing is duplicated here that would drift.

| # | Notebook | Sources |
|---|---|---|
| 00 | start_here | — orientation only; the `uv` / macOS `.pth` note is from this project's own setup |
| 01 | math_toolkit | Scherer ch. 1, 3, 12.1, 12.2.2; `PF2/discr.pdf` pp. 1–4; `Literatura/Úvod do počítačových simulací.pdf` |
| 02 | mechanics_statphys | Stickler, MD and statistical-mechanics chapters; Scherer ch. 16 |
| 03 | fields_continuum | `PF2/main.pdf` pp. 3–8; `PF2/cfd.pdf` |
| 04 | compiled_vs_interpreted | `PF2/intro.pdf`; `PF2/cfd.pdf` ("Programming Languages"); <http://kfe.fjfi.cvut.cz/~kucharik/edu/UNIX/> |
| 05 | chaos_nonlinear | Scherer ch. 22.1 (§22.1.1–22.1.5); Feigenbaum, J. Stat. Phys. 19 (1978) 25; Lorenz, J. Atmos. Sci. 20 (1963) 130 |
| 06 | md_potentials_verlet | Scherer §13.11, §15.2, §16.1; Stickler MD ch.; `2025/lekce2.pptx`; `Literatura/MD1final.pdf`, `MD2final.pdf`, *Molecular Simulations: Fundamentals and Practice*; `2025/Priklady/LJMD.ipynb`, `Verlet.ipynb` |
| 07 | md_thermostats_rdf | Scherer §16.1.2–16.1.4; `2025/lekce2.pptx`, `lekce4.pptx`; `2025/Priklady/Metropolis/radialDistribution.m` |
| 08 | monte_carlo_sampling | Scherer ch. 9.1–9.3; `2025/lekce3.pptx`; `Literatura/Monte Carlo/MC.pdf`, `MC2Final.pdf`; `2025/Priklady/mcint.ipynb` |
| 09 | metropolis_markov | Scherer §9.3.7, §16.2 (Ising); `2025/lekce4.pptx`; `2025/Priklady/Metropolis/*.m`, `Ising/*.m` |
| 10 | mc_transport | Scherer ch. 17 (random walk, Brownian motion); `2025/lekce5.pptx`; `Literatura/Monte Carlo/Monte Carlo Methods for Particle Transport.pdf`, `Neutron transport simulation.pdf`, `PENELOPE-2018`; `2025/Priklady/MC transport/*.m` |
| 11 | pic_tree_codes | `2025/lekce6.pptx`; `PIC and tree code/PIC/Lapenta_KT-2.pdf`; `PIC and tree code/Tree/` (Barnes–Hut octree, long-range interactions, N-body galaxies, grid-free treecode Poisson); Scherer §18.1; `2025/Priklady/PIC/pic.py`, `espic.py`, `integrator.py` |
| 12 | fdm | Scherer §12.2; `PF2/discr.pdf` |
| 13 | fvm | Scherer §12.3, §19.2.4; `PF2/discr.pdf` |
| 14 | fem | Scherer §12.4–12.6; `PF2/discr.pdf`; `Literatura/Computational Electromagnetics.tar` → `FEM.pdf`, *Introduction to the finite element method in electromagnetics*; `2025/Priklady/FEM/fem1d_poisson_commented_v2.py` |
| 15 | fdtd_maxwell | `2025/lekce7.pptx`, `lekce8.pptx`, `lekce9.pptx`; `Literatura/Computational Electromagnetics.tar` → `CEMmethods.pdf`, *Numerical Methods in Photonics*; `2025/Priklady/FDTD/fdtd1d.py`, `finitedifference.py` |
| 16 | euler_equations | `PF2/main.pdf`; `PF2/cfd.pdf`; Scherer ch. 19; `PF2/eul.m` |
| 17 | unstructured_meshes | `PF2/unstruct.pdf`; MSTK, <https://github.com/MeshToolkit/MSTK> |
| 18 | lagrangian_hydro | `PF2/main.pdf`; `PF2/lagr_stag.m`; Caramana, Burton, Shashkov & Whalen, *The construction of compatible hydrodynamics algorithms utilizing conservation of total energy*, JCP 146 (1998) 227 |
| 19 | ale_remap | `PF2/main.pdf`; `PF2/rezone.m`, `remap.m`, `reconstruct.m` |
| 20 | multimaterial | `PF2/main.pdf`; Youngs, *Time-dependent multi-material flow with large fluid distortion* (1982); Dyadechko & Shashkov, moment-of-fluid interface reconstruction |
| 21 | physics_models | `PF2/main.pdf` slides 37–43 — laser absorption, heat conductivity, equations of state, phase transitions. Spitzer & Härm, Phys. Rev. 89 (1953) 977. **Note:** the slide's conductivity formula is Gaussian; in SI it needs (4πε₀)² — see `21` §2 |
| 22 | neural_networks | `2025/lekce10.pptx`; MIT 6.S191, <http://introtodeeplearning.com> (the course the slides draw on); Rumelhart, Hinton & Williams, Nature 323 (1986) 533 |
| 23 | pinns | `2025/lekce10.pptx` (PINN **and SINDy**); Raissi, Perdikaris & Karniadakis, *Physics-informed neural networks*, JCP 378 (2019) 686; Brunton, Proctor & Kutz, PNAS 113 (2016) 3932 (SINDy) |
| 24 | genetic_expert | `2025/lekce10.pptx` (AI methods); the GA and expert-system topics come from the state-exam list, not the deck — see `INDEX.md`. Holland, *Adaptation in Natural and Artificial Systems*, 1975; Huba, *NRL Plasma Formulary*, 2019 (the §8 rule base) |
| 25 | kriging_gp | `2025/lekce11.pptx` — kriging history, variogram, IDW comparison, ordinary kriging, Gaussian processes; Rasmussen & Williams, *Gaussian Processes for Machine Learning*, MIT Press 2006; van Wynsberghe, <https://github.com/cvanwynsberghe/tds-kriging> (the worked example the slides link to) |
| 27 | cell_centred_hydro | the state-exam Q10 wording ("staggered **a cell-centered**"); not in `PF2/main.pdf`, which derives the staggered scheme only. Despres & Mazeran, Arch. Ration. Mech. Anal. 178 (2005) 327 (GLACE); Maire, Abgrall, Breil & Ovadia, SIAM J. Sci. Comput. 29 (2007) 1781 (EUCCLHYD); Dukowicz, JCP 61 (1985) 119 (the acoustic nodal solver) |
| 26 | bayesian_optimisation | `2025/lekce11.pptx` — acquisition functions PI / EI / LCB, exploration vs exploitation; Jones, Schonlau & Welch, *Efficient global optimization of expensive black-box functions*, J. Global Opt. 13 (1998) 455; Shahriari et al., Proc. IEEE 104 (2016) 148 |

## General course literature

- Landau & Páez, *Computational Problems for Physics With Guided Solutions Using Python*,
  CRC Press 2018.
- Landau, Páez & Bordeianu, *A Survey of Computational Physics*, Princeton 2008.
