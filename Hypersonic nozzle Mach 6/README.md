# Mach 6 axisymmetric nozzle study

A new study (December 2026) revisiting the topic of my 2022 B.E. final-year project, which used ANSYS Fluent. The original files are not preserved and no results from 2022 are reproduced here.

[Technical report](report/report.pdf) · [Results and checks](results/summary.json) · [Run instructions](#reproduction)

The MOC wall aligns the flow more closely with the axis. The cone is shorter and has a narrower spread of Mach numbers over its inner 90% of radius. The fine-grid thrust coefficient of the MOC nozzle is 1.79% higher. The Euler results below use converged ANSYS Fluent 2027 R1 runs.

![Computed Mach fields](figures/mach.png)

| Fine-grid metric | Contoured | Conical |
|---|---:|---:|
| Exit Mach, mass weighted | 6.004282 | 5.975941 |
| Discharge coefficient | 0.996379 | 0.996387 |
| Vacuum thrust coefficient | 1.725051 | 1.694754 |
| Exit total pressure / inlet total pressure | 0.9999145 | 1.000029 |
| Core Mach range | 0.1448114 | 0.0750971 |
| Maximum absolute core angle (°) | 0.7837089 | 13.36935 |
| Mass imbalance (%) | 2.732541e-09 | 2.167485e-10 |
| Exit flux discrepancy from profile integration (%) | 0.0007706583 | 0.2611816 |
| Exit Mach GCI | 0.001464% | 0.07631% |
| Discharge coefficient GCI | 0.01776% | 0.02278% |
| Thrust coefficient GCI | 0.01792% | 0.01661% |
| Full exit maximum angle GCI | Unresolved | 0.6402% |
| Axial Mach sample GCI | 0.005293% | 0.08431% |
| Diverging length / throat radius | 66.838 | 23.747 |
| Reference thrust coefficient | 1.73126 | 1.70233 |


![Radial profiles](figures/exit.png)

## Method

Both designs share a 10 mm throat radius, 30 mm inlet radius, 30° contraction and 20 mm radius of curvature at the throat. The design area ratio is 53.17978. The contoured shape uses an inverse axisymmetric characteristic net with a prescribed centreline distribution, a 12° arc departure and a tangent segment. The cone continues at 15°. The report documents the planar and axisymmetric verification tests.

The structured Euler grids have 120 × 24, 240 × 48 and 480 × 96 quadrilateral cells per contour. The solver uses steady, density-based implicit flow with second-order upwind reconstruction, ideal-gas air and a 600 K reservoir. Reservoir pressure is 1 MPa for Euler and 0.1 MPa for the laminar sensitivity case. Three checkpoints test fluxes, exit Mach, thrust stability and RMS density change. The report lists the thresholds and distinguishes steady iteration checks from physical-time convergence.

The outlet momentum term uses Fluent's conserved mass flux times its mass-weighted axial velocity. The pressure term uses Fluent's area average. The primitive-field integral is retained separately in the JSON. Its mass flow exceeds the native flux by more than 0.2% on all three cone grids. For checkpoint stability the code uses the solver mass flux and velocity and pressure averages reconstructed from the exit profile. For the final coefficients it uses native Fluent averages after one refresh iteration. The coarse MOC pilot was reloaded from iteration 342, before its last 90 monitoring iterations. Both the refreshed Mach and outlet mass flow match the final transcript to the reported precision. The mesh study withholds Richardson extrapolation and GCI for oscillation, zero change or observed order outside 0.5 to 3.

## Reproduction

Use Python 3 with NumPy, SciPy, Matplotlib and pytest. Run `python3 -m pytest -q` in this folder to check the published results without Fluent. To regenerate the figures and tables from the published data, run `python3 -m nozzle.publish`. The tests generate missing meshes from the contours. The fine-grid Mach plots use the reduced axial coordinates and Mach numbers in `results/*_mach.npz`. A fresh solver run requires ANSYS Fluent. The original post-processing used Python 3.14, NumPy 2.4.6, SciPy 1.17.1 and Matplotlib 3.10.9.

1. From this folder run `python3 -m nozzle.contours`, `python3 -m nozzle.mesh` and `python3 -m nozzle.journals`. The combined `M6Nozzle.zip` contains the grids, initial fields and one journal per case.
2. Extract the bundle into a new directory on a Fluent machine. Start a fresh 2D double-precision Fluent solver for each journal, with four processes. Set the working directory to the extracted folder. Start a transcript, read the .jou file and stop the transcript. Retain each transcript as the case label with the .trn extension. Use empty output locations to avoid file collisions.
3. Copy the .ip checkpoint files, exit CSVs, summary text files and transcripts into `runs/`. The original run logs are excluded. Use the case labels from step 2 for fresh runs. To reproduce the native force checks, read each converged case and data pair using the sequence in `journals/means.jou` and record means.trn. Keep native ANSYS files on the solver machine.
4. With the exports in place run `python3 -m nozzle.reduce`, `python3 -m nozzle.publish`, `python3 -m nozzle.readme` and `python3 -m pytest -q`. Compile `report/report.tex` twice with pdfLaTeX from the report directory. The generated `meshes/` folder, local `runs/` directory and ZIP archive are excluded from version control. Reduced histories and per-station values are in `results/`.
5. The estimated GCI for each metric and both successive density norms are in [the full record](results/summary.json).

## Limitations

The single laminar run failed the acceptance checks after 3,470 iterations. Its residual maximum was 0.0302. It provides no accepted viscous performance change and has no mesh study. A no-slip wall can produce locally subsonic flow at the exit. The main study assumes steady axisymmetry, a calorically perfect gas and slip walls. Condensation at a nominal 73.2 K, transition, real-gas effects and displacement correction of the MOC wall are outside this model. Near-wall Sutherland transport is extrapolated at low temperature. The theory comparison uses ideal choking. No measured dataset with these conditions or verified original finite-curvature coefficient formula was used.
