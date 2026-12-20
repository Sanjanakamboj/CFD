# OpenFOAM cylinder cases

The [five cases](cases/) cover Reynolds numbers of 10, 40, 100, 200 and 1,000. The two lowest use a steady solver. The unsteady cases track the changing lift force to measure the shedding frequency.

<p align="center">
  <a href="Re100_flow_contours.png"><img src="Re100_flow_contours.png" width="680" alt="Velocity magnitude, pressure and vorticity in the cylinder wake at Re = 100."></a>
  <br>
  <em>The alternating signs of vorticity show the two rows of vortices downstream of the cylinder.</em>
</p>

At Re = 1,000 the two-dimensional turbulence model approximates a three-dimensional wake. The [validation report](../04_research_toolkit/report/report.pdf) compares the force coefficients with published ranges.

[Case generation](build_and_run_cases.py) · [Mesh resolution study](mesh_independence/) · [Streamlines](Re100_flow_streamlines.png) · [Cylinder study](../README.md)
