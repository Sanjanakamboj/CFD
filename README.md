# Computational fluid dynamics

Five studies of nozzle expansion, airfoil separation and cylinder wakes. I use ANSYS Fluent and OpenFOAM for the flow simulations, and Python for geometry, numerical methods and analysis.

## Studies

| Project | Question | Results |
| --- | --- | --- |
| [Mach 6 nozzle](Hypersonic%20nozzle%20Mach%206/) | How does a contoured nozzle compare with a 15° cone at the same exit area? | [Report](Hypersonic%20nozzle%20Mach%206/report/report.pdf) · [Grid study](Hypersonic%20nozzle%20Mach%206/results/gci.json) |
| [NACA 0012 airfoil](Flow%20around%20Airfoil/) | How well does a RANS model predict attached flow at 4°, and what limits the post-stall calculation at Re = 10⁶? | [Report](Flow%20around%20Airfoil/reports/report.pdf) |
| [Flow past a cylinder](Flow%20past%20cylinder/) | How do drag and vortex shedding change from Re = 10 to 1,000? | [Validation report](Flow%20past%20cylinder/04_research_toolkit/report/report.pdf) |
| [Cylinder wake modes](Cylinder%20wake%20POD-SPOD/) | Which wake structures carry the most energy, and how does their frequency compare with the lift signal at Re = 100? | [POD and SPOD figures](Cylinder%20wake%20POD-SPOD/figures/) |
| [Cylinder wake turbulence](Cylinder%20wake%20URANS-LES/) | How closely do 2D URANS and coarse 3D LES reproduce published wake measurements at Re = 3,900? | [Figures](Cylinder%20wake%20URANS-LES/figures/) · [References](Cylinder%20wake%20URANS-LES/references/) |

## Mach 6 nozzle comparison

![Fine-grid Mach contours for the contoured nozzle above and the 15-degree cone below. The panels use different axial scales.](Hypersonic%20nozzle%20Mach%206/figures/mach.png)

The contoured nozzle produced straighter flow. The maximum flow angle inside 90% of the exit radius fell from **13.37°** for the cone to **0.78°**. The cone had a narrower spread of core Mach numbers and a much shorter diverging section. The panels use different axial scales.

These results come from six converged inviscid Fluent runs across three mesh levels per design. A separate laminar run failed the convergence checks. The [technical report](Hypersonic%20nozzle%20Mach%206/report/report.pdf) explains the checks and the limits of the comparison.

## Reproducing the work

Each study has its own solver setup. The [shared Python utilities](cfd_common/) support the OpenFOAM workflows. For the nozzle study, you can verify the supplied results and rebuild the plots with Python, NumPy, SciPy, Matplotlib and pytest. Fluent is needed only to rerun the CFD cases.

```sh
cd "Hypersonic nozzle Mach 6"
python3 -m pytest -q
python3 -m nozzle.publish
```
