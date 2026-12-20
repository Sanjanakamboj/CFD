# Flow Past a Cylinder — CFD Research Project

A from-first-principles study of 2D flow past a circular cylinder, following how
CFD is actually developed in research: physics first, then math, then numerics,
then mesh, then solver, then simulation, then validation.

<p align="center">
  <a href="03_openfoam_study/Re100_flow_streamlines.png"><img src="03_openfoam_study/Re100_flow_streamlines.png" width="680" alt="Streamlines over a velocity map showing an alternating wake behind a cylinder at Re = 100"></a>
  <br>
  <em>At Re = 100, the white streamlines trace the wake as it bends from side to side. Colour shows the local speed.</em>
</p>

```
Physical Problem
      |
Mathematical Model
      |
Numerical Method
      |
Mesh Generation
      |
Solver Development
      |
Simulation
      |
Post-processing
      |
Validation
      |
Extensions
```

## Project structure

| Module | Folder | Contents |
|---|---|---|
| 1. CFD Fundamentals | [`01_cfd_fundamentals/`](01_cfd_fundamentals) | Physics (Re regimes, boundary layer, separation, wake, vortex shedding), governing equations, analytical expectations, domain design + gmsh mesh |
| 2. Numerical Methods | [`02_numerical_methods/`](02_numerical_methods) | FVM theory (control volumes, discretization schemes, SIMPLE/PISO/PIMPLE); a from-scratch Python Navier-Stokes solver (Cartesian grid, immersed boundary) |
| 3. Industrial OpenFOAM Study | [`03_openfoam_study/`](03_openfoam_study) | Re=10/40/100/200/1000 case matrix, mesh-independence study, post-processing |
| 4. Research Toolkit | [`04_research_toolkit/`](04_research_toolkit) | Automation (case generation, running, force/FFT extraction), validation against literature, Reynolds sweeps, final report |

Non-runnable but documented future work: [`extensions_ideas.md`](extensions_ideas.md)
(rotating cylinder, oscillating cylinder FSI, tandem cylinders, square cylinder, LES).

## Conventions

- Non-dimensional: cylinder diameter `D = 1`, freestream velocity `U_inf = 1`.
  Reynolds number is set purely through kinematic viscosity: `nu = U*D/Re`.
- Domain: 8D upstream, 25D downstream (long wake for vortex shedding), ±10D
  top/bottom (5% blockage). Single-cell-thick in z with `empty` front/back
  patches (standard OpenFOAM pseudo-2D convention).
- OpenFOAM runs via Docker (`opencfd/openfoam-default:latest`, v2512), same
  image used in the sibling `openfoam-cases/` project.

## Reynolds number regimes covered

| Re | Flow | Case |
|---|---|---|
| 10 | Steady, symmetric wake | `03_openfoam_study/cases/Re10_simpleFoam` |
| 40 | Steady, recirculation bubble | `03_openfoam_study/cases/Re40_simpleFoam` |
| 100 | Periodic vortex shedding (laminar) | `03_openfoam_study/cases/Re100_icoFoam` |
| 200 | Stronger unsteady vortex shedding | `03_openfoam_study/cases/Re200_icoFoam` |
| 1000 | Turbulent wake | `03_openfoam_study/cases/Re1000_pimpleFoam_kOmegaSST` |

## Drag and shedding frequency

<p align="center">
  <a href="04_research_toolkit/validation_comparison.png"><img src="04_research_toolkit/validation_comparison.png" width="760" alt="OpenFOAM drag coefficients and Strouhal numbers plotted against published ranges across Reynolds numbers"></a>
  <br>
  <em>Blue points show the OpenFOAM results. Grey bars mark the published reference ranges.</em>
</p>

At Re = 100, the simulated Strouhal number was **0.1607**, slightly below the reference range of 0.164–0.167. The [validation report](04_research_toolkit/report/report.pdf) gives the values for each case and examines how the mesh affects the results.
