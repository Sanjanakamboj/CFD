# Shared OpenFOAM utilities

These four Python modules support [Flow past cylinder](../Flow%20past%20cylinder/) and [Flow around Airfoil](../Flow%20around%20Airfoil/). The project drivers define the geometry, boundary conditions and solver settings. The helpers write dictionaries, restore boundary patches, run commands in Docker and read the outputs.

## Modules

| Module | Functions | When to use it |
| --- | --- | --- |
| [foam_dict_helpers.py](foam_dict_helpers.py) | `foam_header`, `write_dict` | Build an OpenFOAM file header and write dictionary text to disk. |
| [patch_splitter.py](patch_splitter.py) | `box_patch`, `normal_patch`, `build_toposet_dict`, `build_create_patch_dict` | Define face selections and generate dictionaries for `topoSet` and `createPatch` after mesh conversion. |
| [docker_runner.py](docker_runner.py) | `run_in_container`, `print_result` | Run a shell script against a case in a container and inspect the captured output. |
| [foam_postprocess.py](foam_postprocess.py) | `parse_residuals`, `is_converged`, `load_force_coeffs`, `force_coeff_tail_stats`, `summarize` | Read solver logs and compute lift and drag statistics from saved histories. |

## Example using a saved force history

Run this from the repository root with Python 3 and NumPy. The example reads the [4° airfoil case](../Flow%20around%20Airfoil/cases/NACA0012_Re1e6_AoA4/) without launching a solver.

```sh
python3 - <<'PY'
from pathlib import Path
from cfd_common.foam_postprocess import force_coeff_tail_stats

case = Path("Flow around Airfoil/cases/NACA0012_Re1e6_AoA4")
history = case / "postProcessing/forceCoeffs1/0/coefficient.dat"
stats = force_coeff_tail_stats(history, tail_fraction=0.10)
print(f"Mean lift coefficient {stats['Cl_mean']:.4f}")
print(f"Mean drag coefficient {stats['Cd_mean']:.5f}")
PY
```

The expected means are **0.2243** for lift and **0.02161** for drag. The helper averages the final 10% of rows with equal weight. With variable time steps, a time-weighted average can differ.

<p align="center">
  <a href="airfoil_force_history.svg"><img src="airfoil_force_history.svg" width="740" alt="Lift and drag over the last 600 airfoil solver iterations, with the final 300 iterations shaded"></a>
  <br>
  <em>The dashed lines show the means computed above. The horizontal axis counts iterations of the steady solver.</em>
</p>

## Working with cases

- **Mesh conversion.** The [airfoil conversion script](../Flow%20around%20Airfoil/solver/run_case.py) shows how to split a merged boundary into named patches. The helpers generate dictionary text. OpenFOAM applies it with `topoSet` and `createPatch`.
- **Container execution.** `run_in_container` expects an absolute host case path and a working Docker CLI. Its default image is `opencfd/openfoam-default:latest`. It copies the case into `/work`, runs the commands there and copies the files back into the host case directory. Existing files can be overwritten.
- **Run checks.** The copy-back step can succeed after a solver command fails. Inspect the solver log and output files as well as the return code. `is_converged` checks the latest recorded initial residuals for the requested fields. It does not check mass balance or force stability.

[Back to the CFD project directory](../README.md)
