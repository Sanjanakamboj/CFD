# Cylinder wake validation

The [postprocessor](automation/postprocess.py) reads force histories from the [OpenFOAM cases](../03_openfoam_study/cases/). The [validation script](validation.py) compares mean drag and the shedding frequency from the lift signal with published ranges.

<p align="center">
  <a href="validation_comparison.png"><img src="validation_comparison.png" width="760" alt="OpenFOAM drag coefficients and Strouhal numbers against reference ranges across Reynolds numbers."></a>
  <br>
  <em>At Re = 100 the shedding frequency gives a Strouhal number of 0.1607, just below the reference range of 0.164 to 0.167.</em>
</p>

[Validation report](report/report.pdf) · [Mesh resolution study](../03_openfoam_study/mesh_independence/) · [Cylinder study](../README.md)
