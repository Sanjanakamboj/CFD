# Computational fluid dynamics

These studies use OpenFOAM, ANSYS Fluent and Python to examine cylinder wakes, airfoil separation and nozzle expansion. The wake studies connect direct simulation with stability analysis and pressure inference from sparse measurements. FlowSleuth uses solver logs to investigate failed runs.

## Project directory

| Folder | Focus | Report or results |
| --- | --- | --- |
| [Flow past cylinder](Flow%20past%20cylinder/) | Drag and vortex shedding across five Reynolds numbers | [Validation report](Flow%20past%20cylinder/04_research_toolkit/report/report.pdf) |
| [Cylinder wake POD-SPOD](Cylinder%20wake%20POD-SPOD/) | Energy and frequency of coherent wake structures | [Mode plots](Cylinder%20wake%20POD-SPOD/figures/) |
| [Cylinder wake URANS-LES](Cylinder%20wake%20URANS-LES/) | Two turbulence models compared with published benchmarks | [Comparison table](Cylinder%20wake%20URANS-LES/results/comparison_table.md) |
| [Flow around Airfoil](Flow%20around%20Airfoil/) | Attached and separated flow over a NACA 0012 airfoil | [Airfoil report](Flow%20around%20Airfoil/reports/report.pdf) |
| [Hypersonic nozzle Mach 6](Hypersonic%20nozzle%20Mach%206/) | Exit flow and thrust for two nozzle contours | [Nozzle report](Hypersonic%20nozzle%20Mach%206/report/report.pdf) |
| [Pressure inference with PINNs](Pressure%20inference%20with%20PINNs/) | Pressure reconstruction from sparse velocity samples | [Error summary](Pressure%20inference%20with%20PINNs/results/summary.md) |
| [Linear stability and resolvent analysis](Linear%20stability%20and%20resolvent%20analysis/) | Growth and amplification of wake disturbances | [Wake results](Linear%20stability%20and%20resolvent%20analysis/results/cylinder_mean_flow.json) |
| [FlowSleuth](FlowSleuth/) | Diagnosis of failed solver runs | [Example report](FlowSleuth/evaluation/results/case-12-report.md) |
| [cfd_common](cfd_common/) | Shared Python utilities for OpenFOAM | [Utility guide](#shared-utilities) |

## Studies

### Flow past a cylinder

The [cylinder study](Flow%20past%20cylinder/README.md) connects a Python Navier–Stokes solver with a series of two-dimensional OpenFOAM cases at Reynolds numbers (Re) of 10, 40, 100, 200 and 1,000. The wake is steady at Re = 40 and sheds alternating vortices at Re = 100. At Re = 100, the coarse and medium grids both gave a Strouhal number of **0.1607**, a dimensionless measure of the shedding frequency.

<p align="center">
  <a href="Flow%20past%20cylinder/03_openfoam_study/Re100_flow_streamlines.png"><img src="Flow%20past%20cylinder/03_openfoam_study/Re100_flow_streamlines.png" width="680" alt="White streamlines trace an oscillating low-speed wake behind the cylinder."></a>
  <br>
  <em>At Re = 100, the low-speed wake bends from side to side behind the cylinder.</em>
</p>

[Numerical methods](Flow%20past%20cylinder/02_numerical_methods/) · [OpenFOAM cases](Flow%20past%20cylinder/03_openfoam_study/) · [Analysis tools](Flow%20past%20cylinder/04_research_toolkit/)

### Cylinder wake modes

A separate Re = 100 simulation supplies 2,000 velocity snapshots for proper orthogonal decomposition (POD) and its spectral form (SPOD). The first POD mode pair captured **95.8%** of the fluctuating kinetic energy in the wake window. The SPOD peak at a Strouhal number of 0.1707 agreed closely with the value of 0.1706 from the lift signal.

<p align="center">
  <a href="Cylinder%20wake%20POD-SPOD/figures/Re100_pod_modes.png"><img src="Cylinder%20wake%20POD-SPOD/figures/Re100_pod_modes.png" width="680" alt="Mean and instantaneous vorticity above six POD modes, arranged in pairs."></a>
  <br>
  <em>The first two modes capture the alternating vortices. Higher modes show finer structures.</em>
</p>

[Decomposition code](Cylinder%20wake%20POD-SPOD/podspod/) · [Energy distribution](Cylinder%20wake%20POD-SPOD/figures/Re100_pod_energy.png) · [Frequency spectrum](Cylinder%20wake%20POD-SPOD/figures/Re100_spod_spectrum.png)

### Cylinder wake turbulence

At Re = 3,900, the study compares two-dimensional unsteady Reynolds-averaged Navier–Stokes (URANS) modelling with a coarse three-dimensional large eddy simulation (LES). Relative to a published direct numerical simulation, URANS overpredicted mean drag by **54%** and LES by **13%**. Both predicted a shorter recirculation region than the reference.

<p align="center">
  <a href="Cylinder%20wake%20URANS-LES/figures/centreline_velocity.png"><img src="Cylinder%20wake%20URANS-LES/figures/centreline_velocity.png" width="680" alt="Mean centreline velocity for URANS and LES against published cylinder wake measurements."></a>
  <br>
  <em>The LES curve follows the measured reverse flow more closely near the cylinder.</em>
</p>

[Case setup](Cylinder%20wake%20URANS-LES/case/) · [Wake profiles](Cylinder%20wake%20URANS-LES/figures/profiles_mean_velocity.png) · [Reference data](Cylinder%20wake%20URANS-LES/references/)

### Flow around a NACA 0012 airfoil

This OpenFOAM study examines attached flow at 4° angle of attack and unsteady separation after stall at Re = 10⁶. At 4°, the computed lift coefficient was **0.224**, compared with 0.4283 from XFOIL. The report investigates the unresolved lift and drag discrepancies alongside the effects of leading-edge mesh resolution on the post-stall cases.

<p align="center">
  <a href="Flow%20around%20Airfoil/postprocessing/NACA0012_flow_streamlines.png"><img src="Flow%20around%20Airfoil/postprocessing/NACA0012_flow_streamlines.png" width="680" alt="White streamlines over a velocity map around the NACA 0012 airfoil at 4 degrees."></a>
  <br>
  <em>At 4° angle of attack, the flow accelerates over the upper surface near the leading edge.</em>
</p>

[Case generation](Flow%20around%20Airfoil/main.py) · [Flow contours](Flow%20around%20Airfoil/postprocessing/NACA0012_flow_contours.png) · [XFOIL comparison](Flow%20around%20Airfoil/validation/cp_comparison.png)

### Mach 6 nozzle design

Six inviscid ANSYS Fluent runs compare a nozzle designed by the method of characteristics with a 15° cone on three grids each. The contoured nozzle produced straighter core flow and a **1.79% higher vacuum thrust coefficient**. The shorter cone had a narrower range of core Mach numbers. A separate laminar run failed the convergence checks and is excluded from the performance comparison.

<p align="center">
  <a href="Hypersonic%20nozzle%20Mach%206/figures/mach.png"><img src="Hypersonic%20nozzle%20Mach%206/figures/mach.png" width="680" alt="Mach number fields in the contoured nozzle above and the 15-degree cone below."></a>
  <br>
  <em>Both nozzles use the same Mach colour scale. The axial scales differ.</em>
</p>

[Design code](Hypersonic%20nozzle%20Mach%206/nozzle/) · [Exit profiles](Hypersonic%20nozzle%20Mach%206/figures/exit.png) · [Grid convergence](Hypersonic%20nozzle%20Mach%206/results/gci.json)

### Pressure from sparse velocity data

Can we recover pressure without measuring it? A physics-informed neural network uses 1,000 noise-free velocity samples and the governing equations for steady cylinder flow at Re = 40. Compared with OpenFOAM, the inferred pressure field has a relative L₂ error of **0.54%** after removing the mean pressure. With only 25 samples, one of two training runs failed.

<p align="center">
  <a href="Pressure%20inference%20with%20PINNs/figures/cylinder_fields.png"><img src="Pressure%20inference%20with%20PINNs/figures/cylinder_fields.png" width="680" alt="Neural network and OpenFOAM predictions of velocity and pressure in the cylinder wake, with their differences."></a>
  <br>
  <em>The network learned from velocity samples alone. Pressure provides an independent check.</em>
</p>

[Reference cases](Pressure%20inference%20with%20PINNs/openfoam/) · [Noise sensitivity](Pressure%20inference%20with%20PINNs/figures/cylinder_sensitivity.png) · [Reproduction guide](Pressure%20inference%20with%20PINNs/README.md)

### Stability of the cylinder wake

The analysis follows the time-averaged wake of a cylinder at Re = 100. The local model places the end of the absolutely unstable region **1.94 diameters** behind the cylinder centre. Two fits give a shedding frequency about 4% below the value measured in the same simulation.

<p align="center">
  <a href="Linear%20stability%20and%20resolvent%20analysis/figures/fig09_cylinder_mean_flow.png"><img src="Linear%20stability%20and%20resolvent%20analysis/figures/fig09_cylinder_mean_flow.png" width="680" alt="Local stability results at successive stations along the mean cylinder wake."></a>
  <br>
  <em>The mean recirculation region ends at 1.86 diameters, just before the change in stability.</em>
</p>

[Analysis code](Linear%20stability%20and%20resolvent%20analysis/lsr/) · [Benchmark tests](Linear%20stability%20and%20resolvent%20analysis/tests/test_benchmarks.py) · [Amplification](Linear%20stability%20and%20resolvent%20analysis/figures/fig06_resolvent_gain.png)

### Diagnosing solver failures

FlowSleuth traces solver symptoms back to specific lines in the case settings and logs. On **12 synthetic cases**, it identified all 12 labelled initiating causes. The keyword baseline found eight. The comparison measures performance on this fixed benchmark.

[Demo instructions](FlowSleuth/docs/reproduction.md) · [Scoring method](FlowSleuth/docs/evaluation.md) · [Sample diagnosis](FlowSleuth/evaluation/results/case-12-report.md)

## Shared utilities

The [cfd_common](cfd_common/) folder contains Python helpers used by the OpenFOAM projects.

| Module | Purpose |
| --- | --- |
| [docker_runner.py](cfd_common/docker_runner.py) | Run OpenFOAM commands in Docker and transfer case files between the host and container. |
| [foam_dict_helpers.py](cfd_common/foam_dict_helpers.py) | Write OpenFOAM dictionaries for case setup. |
| [patch_splitter.py](cfd_common/patch_splitter.py) | Restore named boundary patches after importing a mesh from Gmsh. |
| [foam_postprocess.py](cfd_common/foam_postprocess.py) | Read solver residuals and force coefficient histories. |

## Running the studies

Start in the project folder you want to explore. Each project has its own settings and dependencies. The [cylinder](Flow%20past%20cylinder/main.py) and [airfoil](Flow%20around%20Airfoil/main.py) workflows have Python entry points. The wake studies include scripts for [POD and SPOD](Cylinder%20wake%20POD-SPOD/run_all.sh) and [URANS and LES](Cylinder%20wake%20URANS-LES/reproduce.sh). The [nozzle instructions](Hypersonic%20nozzle%20Mach%206/README.md#reproduction) cover both rebuilding the figures from saved results and rerunning the Fluent cases.

For the [pressure study](Pressure%20inference%20with%20PINNs/README.md), start with the saved reference fields. The [stability examples](Linear%20stability%20and%20resolvent%20analysis/README.md) run with NumPy and SciPy. Repeating the final cylinder calculation requires a separate mean-flow file. The [FlowSleuth demo](FlowSleuth/docs/reproduction.md) includes its own synthetic cases.
