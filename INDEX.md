# Index — exam topic → notebook

Notebooks are organised by method, not by exam. This file is the other view.

All 28 English notebooks (`00`–`27`) exist and build. Czech exists for `00`–`09`; the
rest is on the worklist in `plan.md`.

## State exam — "Metody počítačové fyziky"

The 12-question elective list. Each row gives the notebook that *is* the answer, the
sections covering each sub-topic, and anything you would need from elsewhere.

| # | Question | Answer | Where the sub-topics are |
|---|---|---|---|
| 1 | Programovací jazyky pro vědecké počítání: kompilované a interpretované jazyky, nástroje pro překlad, ladění a detekci chyb | **`04`** | compiled vs interpreted §2; the same algorithm three ways §3; build tools and `cmake` §4; C++/Python cross-validation §5 (agree to 1e-12); the benchmark §6 (**95×** on the same LJ-MD algorithm); debugging and error detection §7 (lldb, ASan, UBSan, `leaks`); profiling §8; GNU↔macOS tool table §9; reference programs in `cpp/` |
| 2 | Aplikace metod umělé inteligence v přírodních vědách: neuronové sítě, strojové učení, genetické algoritmy, expertní systémy | **`22`, `24`** + `23`, `25`, `26` | neural networks `22` (perceptron §5 → backprop §3 → overfitting §7c); genetic algorithms `24` §2–§7; expert systems `24` §8; machine learning more broadly — PINNs and SINDy `23`, GP regression `25`, Bayesian optimisation `26` |
| 3 | Chaotické mapy, atraktor, bifurkace, bifurkační diagram, chaotické ODR, Lyapunovův koeficient, Shannonova entropie, aplikace chaosu | **`05`** | logistic map §4; bifurcation diagram §5; **Lyapunov exponent** and Feigenbaum δ §6; **Shannon entropy** §8; chaotic ODEs — the Lorenz attractor §8; and §7b, where the transient contaminates the Lyapunov average (−0.23 at n=20 against −1.99 converged) |
| 4 | Základní algoritmus klasické molekulární dynamiky, párové interakční potenciály a metody integrace pohybových rovnic částic | **`06`, `07`** | the LJ potential and its cutoff `06` §2–§3; velocity Verlet and why it is symplectic `06` §4, with measured order 2.003 §6; Euler's blow-up `06` §7a; thermostats and ensembles `07` §2–§4; **RDF and coordination number** `07` §5; how much sampling is enough `07` §6 |
| 5 | Základní algoritmus PIC, porovnání náročnosti s klasickou MD, stabilita metody z hlediska velikosti časového kroku, interpolace veličin na výpočetní síť | **`11`** | the PIC cycle §2–§3; CIC deposit/interpolate §3; **stability ω_pΔt ≲ 2** §2 and grid heating §7a (measured 1.05 → 1.87); cost vs MD and Barnes–Hut §8; growth rate verified against the dispersion relation (0.3303 vs 0.3305) §6 |
| 6 | Metoda konečných diferencí: konečné diference, diferenční schémata, explicitní/implicitní schémata | **`12`** | difference operators §2; FTCS / BTCS / Crank–Nicolson §3; von Neumann stability and the amplification factor §2, §5; measured orders 1.005 and 2.001 §6; CN ringing §7b; a first-order BC destroying the global order §7c |
| 7 | Metoda konečných objemů: integrální tvar rovnic, integrální průměry, metody pro integraci | **`13`** | integral form and cell averages §2; why conservation is structural §2; Godunov's theorem and flux limiters §3; the conservative-vs-non-conservative shock speed demo §7a (half the mass lost); limiter comparison §7c |
| 8 | Metoda konečných prvků: aproximace řešení, vlastnosti bazických funkcí, aplikace na vybranou PDR | **`14`** | strong → weak → Galerkin form §2; **hat functions**, partition of unity, compact support §4; assembly and the sparsity it buys §5; measured orders 1.997 (linear) and 2.998 (quadratic) §6; under-integrating the load vector §7a; **applied to** 1D Poisson §5 and advection–diffusion §7c |
| 9 | Počítačová dynamika stlačitelných tekutin: zákony zachování, Eulerovy rovnice, Eulerovské numerické metody | **`16`** | conservation laws and the Euler system §2; eigenstructure and the three waves §2; the exact Riemann solver §3 (matches Toro to 5 digits); Lax–Friedrichs, Lax–Wendroff, HLL, HLLC §3–§5; why order caps at ~0.6 on a discontinuity §6 |
| 10 | Lagrangeovské hydrodynamické metody na pohyblivé výpočetní síti: **staggered a cell-centered** diskretizace, kompatibilní schéma | **`18` + `27`** | **staggered** `18` §2–§3; **compatible scheme** `18` §2 and §7a (energy conserved to 2.2e-16; break it and it leaks 1e-3); artificial viscosity `18` §2, §7b; Noh wall heating `18` §7c. **cell-centred** `27`: the nodal Riemann solver §2–§3, total-energy formulation §2, conservation by flux telescoping §5 (drift exactly 0), **no artificial viscosity needed** §4, and the price — dissipation it cannot switch off §7a (0.9× at the shock, 7.1× in the rarefaction fan). Side-by-side table `27` §8 |
| 11 | ALE metody pro hydrodynamiku: vyhlazování sítí, konzervativní interpolace, rekonstrukce funkcí, integrace pomocí průniků a posunutých oblastí | **`19`** + `17`, `20` | mesh smoothing (Laplace, Winslow, condition number) `19` §2, §7c and `17` §5, §7b; reconstruction and the Barth–Jespersen limiter `19` §2–§4; conservative remap `19` §5 (mass to 1e-15 over 200 cycles); **intersections vs swept regions** `19` §2, §7b; mesh representation `17`; multi-material reconstruction `20` |
| 12 | Základní modely fyzikálních jevů v hydrodynamických kódech: modely absorpce, vedení tepla, stavové rovnice | **`21`** | EOS — ideal, stiffened, tabulated §2, §4; heat conduction, Spitzer–Härm, and why it must be implicit §2, §5; the flux limiter §7b; laser absorption — critical surface and inverse bremsstrahlung §2, §7c (31× difference in peak deposition) |

### A note on Q10

The two families answer the same question and differ only in **where the velocity lives**.
Everything else follows from that one choice, and `27` §8 tabulates it. The short version:

- **staggered** (`18`) — velocity on the nodes, needs a dual mesh and an artificial
  viscosity, gets exact energy conservation from a carefully balanced identity. 1D accuracy:
  order ~1.0.
- **cell-centred** (`27`) — everything in the cell, mesh velocity from a nodal Riemann
  solver, needs no viscosity at all, gets energy conservation free from flux form. 1D
  accuracy: order ~0.6, four times the error of staggered at 200 cells.

The reversal worth knowing: in 1D staggered wins, which is why `lagr_stag.m` is the course's
reference code. In 2D on unstructured meshes the dual-mesh requirement is severe enough that
the cell-centred family has largely taken over new codes (GLACE, EUCCLHYD) — and that is why
the question asks for both.

### Questions with no exam row of their own

These notebooks are not any one question's answer, but they are prerequisites that the
questions assume:

| Notebook | Why it is needed |
|---|---|
| `00`–`03` | the primers: tooling, the maths toolkit, mechanics and statistical physics, fields and continuum (conservation laws, characteristics, **why shocks form** — assumed by Q7, Q9, Q10) |
| `08`, `09`, `10` | Monte Carlo — on the CF1 list below, not on this elective's |
| `15` | FDTD and Maxwell — on the CF1 list below |
| `17`, `20` | mesh representation and multi-material, which Q11 draws on |
| `27` | shares Q10 with `18`; see the note above |
| `25`, `26` | kriging, GPs and Bayesian optimisation — "strojové učení" in Q2, and the surrogate route into Q12's expensive models |

## Počítačová fyzika 1 — oral exam topics

Source: `Otázky ke zkoušce z Počítačové fyziky 1` (2025). You pick one method and present it.

| Topic | Notebook |
|---|---|
| Klasická MD v mikrokanonickém i kanonickém souboru, okrajové podmínky, Verletovo schéma, měření teploty, párové potenciály, radiální distribuční funkce | `06`, `07` |
| Metropolisův algoritmus, importance sampling, matice přechodu, Markovův proces, ergodická hypotéza, zlomek přijetí | `08`, `09` |
| MC simulace transportu částic, opilá procházka, typy interakcí, úhly rozptylu, ztráta energie, condensed history, ruská ruleta | `10` |
| Particle-in-Cell — Vlasovova rovnice, aproximace distribuční funkce, tvary částic, interpolace polí, porovnání s MD a stromovým kódem, stabilita | `11` |
| Maxwellovy rovnice metodou konečných diferencí v časové doméně, Yeeho síťka, okrajové podmínky, numerická disperze a stabilita | `15` |
| Maxwellovy rovnice metodou konečných prvků v 1D, silná a slabá formulace, 1D konečné prvky, Galerkinova metoda | `14` |
| Hluboké neuronové sítě, perceptron, aktivační funkce, backpropagation, loss funkce, regularizace, PINNs | `22`, `23` |

### Test topics ("na které oblasti se soustředit")

| Area | Notebook |
|---|---|
| Jednoduché párové potenciály; pohybové rovnice, Verlet a proč je vhodný; počáteční a okrajové podmínky; krátko- a dlouhodosahové potenciály | `06` |
| Termodynamické soubory NVE vs NVT; radiální a párová korelační funkce | `07` |
| MC integrace: generování náhodných čísel inverzí a zamítnutím, obyčejné MC, importance sampling | `08` |
| MC transport: střední volná dráha, účinný průřez, brzdná síla, úhly rozptylu | `10` |
| MC v termodynamice: matice přechodu, krok Metropolise, ergodická hypotéza, Markovův proces | `09` |
| PIC: Vlasovova rovnice, rozdíl PIC / stromový kód / MD, vhodnost a stabilita | `11` |
| Maxwell: časový vývoj, numerická disperze, stabilita, FDTD, Yeeho síťka, FEM/Galerkin, přiblížení podle vlnové délky | `14`, `15` |
| Neuronové sítě: perceptron, hluboké sítě, loss funkce a princip učení, PINN | `22`, `23` |

## Počítačová fyzika 2 — syllabus

Source: `refs/PF2/intro.pdf`.

| Topic | Notebook |
|---|---|
| Computational fluid dynamics, Euler equations | `16` |
| Methods for PDE discretization, FDM/FVM/FEM | `12`, `13`, `14` |
| Eulerian methods | `16` |
| Representation of unstructured computational mesh | `17` |
| Code modifications, use of external libraries | `04` |
| Code debugging and profiling (gdb, gprof); memory leaks and bad access (valgrind) | `04` |
| Staggered Lagrangian hydrodynamics — derivation, conservativity | `18` |
| ALE — mesh rezoning (smoothing), function reconstruction, remap | `19` |
| Basic models of physics — laser absorption, heat conductivity, phase transitions, EOS | `21` |
| Applications in laser-generated plasma physics | `21` |
| Multi-material hydrodynamics, material reconstruction | `20` |

## Beyond the courses

| Topic | Notebook | Why it is here |
|---|---|---|
| Chaos: maps, bifurcation, Lyapunov exponent, Shannon entropy | `05` | Scherer ch. 22, and state-exam Q3 |
| Genetic algorithms, expert systems | `24` | state-exam Q2; `lekce10` covers neither, so the GA material comes from the exam list itself |
| SINDy — recovering the governing equation from data | `23` §8 | `lekce10`; the complement to a PINN, and the only method here whose output is a readable formula |
| Kriging, IDW, variograms, Gaussian processes | `25` | `lekce11`; surrogate modelling, useful well outside physics |
| Bayesian optimisation | `26` | `lekce11`; the reason `25`'s uncertainty estimate matters |
