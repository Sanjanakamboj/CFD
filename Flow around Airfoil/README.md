# Flow around a NACA 0012 airfoil

[Technical report](reports/report.pdf) · [Case files](cases/) · [Pressure comparison](validation/cp_comparison.png) · [All CFD projects](../README.md)

This OpenFOAM study examines how a symmetric airfoil generates lift at 4° and how the wake changes at higher angles of attack. The cases use a chord Reynolds number of **1 million**, a Gmsh mesh with a target wall distance of **y⁺ = 1**, and the k–ω SST turbulence model.

<p align="center">
  <a href="postprocessing/NACA0012_flow_streamlines.png"><img src="postprocessing/NACA0012_flow_streamlines.png" width="680" alt="Streamlines over a velocity magnitude map around the NACA 0012 airfoil at four degrees"></a>
  <br>
  <em>At 4°, the flow accelerates over the upper surface near the leading edge.</em>
</p>

## Results

The table gives arithmetic means over the final 10% of the rows in each saved force history. Each angle links to its source data.

| Angle of attack | OpenFOAM solver | Mean lift coefficient | Mean drag coefficient |
| --- | --- | ---: | ---: |
| [4°](cases/NACA0012_Re1e6_AoA4/postProcessing/forceCoeffs1/0/coefficient.dat) | Steady `simpleFoam` | 0.2243 | 0.02161 |
| [17°](cases/NACA0012_Re1e6_AoA17_unsteady/postProcessing/forceCoeffs1/0/coefficient.dat) | Unsteady `pimpleFoam` | 1.6807 | 0.07838 |

**At 4°**, XFOIL gave a lift coefficient of 0.4283 and a drag coefficient of 0.0073. The OpenFOAM case underpredicted lift and overpredicted drag. The [report](reports/report.pdf) identifies the upper and lower far-field boundary conditions as a possible cause. A corrected 4° rerun is still needed to test that explanation.

**At 17°**, the [unsteady case](postprocessing/NACA0012_AoA17_shedding_contours.png) reached the end of the run with nearly steady lift. It did not establish periodic shedding. Separate 20° attempts encountered [instability near the leading edge](postprocessing/LE_omega_precrash.png) and yielded no reliable force comparison.

## Check the saved results

Run this from the repository root with Python 3 and NumPy. It reads the two tracked histories without starting Docker or changing any files.

```sh
python3 - <<'PY'
from pathlib import Path
from cfd_common.foam_postprocess import force_coeff_tail_stats

cases = Path("Flow around Airfoil/cases")
for name in ["NACA0012_Re1e6_AoA4", "NACA0012_Re1e6_AoA17_unsteady"]:
    history = cases / name / "postProcessing/forceCoeffs1/0/coefficient.dat"
    stats = force_coeff_tail_stats(history, tail_fraction=0.1)
    print(f"{name}  Cl={stats['Cl_mean']:.4f}  Cd={stats['Cd_mean']:.5f}")
PY
```

## Before rerunning the cases

The [driver](main.py) uses relative paths from this folder. It builds the [mesh](mesh/mesh_generator.py), converts it with OpenFOAM, and writes case dictionaries using [config.py](config.py) and the [case templates](cases/case_templates.py). This workflow uses Python, NumPy, Gmsh, Docker and the [shared OpenFOAM helpers](../cfd_common/).

**Solver selection needs attention.** The current driver passes `simpleFoam` to both cases and reads `log.simpleFoam`. The [17° control dictionary](cases/NACA0012_Re1e6_AoA17_unsteady/system/controlDict) specifies `pimpleFoam`. For a fresh run, match the solver and log filename to each case. Work in a separate checkout because the driver rewrites case files and replaces existing meshes.
