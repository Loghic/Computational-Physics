# Index — exam topic → notebook

Notebooks are organised by method, not by exam. This file is the other view.
`✓` means the notebook exists; otherwise it is still on the worklist in `plan.md`.

## Počítačová fyzika 1 — oral exam topics

Source: `Otázky ke zkoušce z Počítačové fyziky 1` (2025). You pick one method and present it.

| Topic | Notebook |
|---|---|
| Klasická MD v mikrokanonickém i kanonickém souboru, okrajové podmínky, Verletovo schéma, měření teploty, párové potenciály, radiální distribuční funkce | `06` ✓, `07` |
| Metropolisův algoritmus, importance sampling, matice přechodu, Markovův proces, ergodická hypotéza, zlomek přijetí | `08`, `09` |
| MC simulace transportu částic, opilá procházka, typy interakcí, úhly rozptylu, ztráta energie, condensed history, ruská ruleta | `10` |
| Particle-in-Cell — Vlasovova rovnice, aproximace distribuční funkce, tvary částic, interpolace polí, porovnání s MD a stromovým kódem, stabilita | `11` |
| Maxwellovy rovnice metodou konečných diferencí v časové doméně, Yeeho síťka, okrajové podmínky, numerická disperze a stabilita | `15` |
| Maxwellovy rovnice metodou konečných prvků v 1D, silná a slabá formulace, 1D konečné prvky, Galerkinova metoda | `14` |
| Hluboké neuronové sítě, perceptron, aktivační funkce, backpropagation, loss funkce, regularizace, PINNs | `22`, `23` |

### Test topics ("na které oblasti se soustředit")

| Area | Notebook |
|---|---|
| Jednoduché párové potenciály; pohybové rovnice, Verlet a proč je vhodný; počáteční a okrajové podmínky; krátko- a dlouhodosahové potenciály | `06` ✓ |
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
| Code modifications, use of external libraries | `04` ✓ |
| Code debugging and profiling (gdb, gprof); memory leaks and bad access (valgrind) | `04` ✓ |
| Staggered Lagrangian hydrodynamics — derivation, conservativity | `18` |
| ALE — mesh rezoning (smoothing), function reconstruction, remap | `19` |
| Basic models of physics — laser absorption, heat conductivity, phase transitions, EOS | `21` |
| Applications in laser-generated plasma physics | `21` |
| Multi-material hydrodynamics, material reconstruction | `20` |

## Beyond the courses

| Topic | Notebook | Why it is here |
|---|---|---|
| Chaos: maps, bifurcation, Lyapunov exponent, Shannon entropy | `05` ✓ | Scherer ch. 22; the cheapest route to understanding sensitivity to initial conditions, which MD depends on |
| Genetic algorithms, expert systems | `24` | rounds out the data-driven part |
| Kriging, IDW, variograms | `25` | CF1 lekce 11; surrogate modelling, useful well outside physics |

## State exam — "Metody počítačové fyziky"

Not mapped yet: the 12-question list needs pasting in. See `plan.md` → Open.
