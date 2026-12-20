# Finite volume methods

The [worked example](01_fvm_theory.py) illustrates how a convection scheme can change a sharp step. The script constructs the two profiles with a moving average and a local oscillation to illustrate these effects.

<p align="center">
  <a href="discretization_schemes.png"><img src="discretization_schemes.png" width="680" alt="An exact step, a smoothed upwind profile and an oscillatory central profile."></a>
  <br>
  <em>The upwind example broadens the step. The central example preserves a sharper edge but overshoots near it.</em>
</p>

The [OpenFOAM study](../03_openfoam_study/) uses SIMPLE for steady flow, PISO for unsteady laminar flow and PIMPLE for the Re = 1,000 case.

[Cylinder study](../README.md) · [Case definitions](../03_openfoam_study/case_templates.py)
