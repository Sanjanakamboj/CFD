# Mesh resolution at Re = 100

The [grid study](run_study.py) reuses the [standard cylinder case](../cases/Re100_icoFoam/) for the medium resolution. Refining the mesh from 12,490 to 45,484 cells reduced the mean drag coefficient from **1.335 to 1.294**. The Strouhal number stayed at 0.1607 to four decimal places.

<p align="center">
  <a href="../../01_cfd_fundamentals/04_domain_and_mesh/mesh/mesh_preview.png"><img src="../../01_cfd_fundamentals/04_domain_and_mesh/mesh/mesh_preview.png" width="760" alt="Full domain and local mesh refinement at the cylinder surface and in the near wake."></a>
  <br>
  <em>The standard grid uses smaller cells near the wall and in the wake where the vortices form.</em>
</p>

The [report](../../04_research_toolkit/report/report.pdf) lists a fine mesh of 167,536 cells but gives no drag or shedding values for it. The comparison above therefore covers the coarse and medium grids only.

[Coarse case](coarse/Re100_icoFoam/) · [Fine case](fine/Re100_icoFoam/) · [OpenFOAM study](../README.md)
