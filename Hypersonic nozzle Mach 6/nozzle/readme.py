from .post import loadj,root,res
a=loadj('summary');s=a['runs'];g=a['gci'];z=a['contrast'];w=s['lam']
m=s['moc96'];c=s['cone96']
def compact(x):
    return f"{x['gci_pct']:.4g}%" if 'gci_pct' in x else 'Unresolved'
note='A new study (December 2026) revisiting the topic of my 2022 B.E. final-year project, which used ANSYS Fluent. The original files are not preserved and no results from 2022 are reproduced here.'
table="""| Fine-grid metric | Contoured | Conical |
|---|---:|---:|
"""
for n,k in [('Exit Mach, mass weighted','solver_M'),('Discharge coefficient','cd'),('Vacuum thrust coefficient','cf'),('Exit total pressure / inlet total pressure','native_pt_ratio'),('Core Mach range','core_span'),('Maximum absolute core angle (°)','core_max_angle'),('Mass imbalance (%)','imbalance_pct'),('Exit flux discrepancy from profile integration (%)','flux_difference_pct')]:
    table+=f"| {n} | {m[k]:.7g} | {c[k]:.7g} |\n"
for n,k in [('Exit Mach','solver_M'),('Discharge coefficient','cd'),('Thrust coefficient','cf'),('Full exit maximum angle','angle'),('Axial Mach sample','axis_M')]:
    table+=f"| {n} GCI | {compact(g['moc'][k])} | {compact(g['cone'][k])} |\n"
table+=f"""| Diverging length / throat radius | {a['design']['trials']['12']['length']:.3f} | {a['design']['cone_length']:.3f} |
| Reference thrust coefficient | {a['reference']['cf']:.5f} | {a['reference']['cone_cf']:.5f} |
"""
limitations=f"""The single laminar run failed the acceptance checks after {w['iteration']:,} iterations. Its residual maximum was {w['peak_residual']:.3g}. It provides no accepted viscous performance change and has no mesh study. A no-slip wall can produce locally subsonic flow at the exit. The main study assumes steady axisymmetry, a calorically perfect gas and slip walls. Condensation at a nominal {a['reference']['exit_T']:.1f} K, transition, real-gas effects and displacement correction of the MOC wall are outside this model. Near-wall Sutherland transport is extrapolated at low temperature. The theory comparison uses ideal choking. No measured dataset with these conditions or verified original finite-curvature coefficient formula was used."""
(root/'README.md').write_text(f"""# Mach 6 axisymmetric nozzle study

{note}

[Technical report](report/report.pdf) · [Results and checks](results/summary.json) · [Run instructions](#reproduction)

The MOC wall aligns the flow more closely with the axis. The cone is shorter and has a narrower spread of Mach numbers over its inner 90% of radius. The fine-grid thrust coefficient of the MOC nozzle is {z['cf_pct']:.2f}% higher. The Euler results below use converged ANSYS Fluent 2027 R1 runs.

![Computed Mach fields](figures/mach.png)

{table}

![Radial profiles](figures/exit.png)

## Method

Both designs share a 10 mm throat radius, 30 mm inlet radius, 30° contraction and 20 mm radius of curvature at the throat. The design area ratio is {a['reference']['area']:.5f}. The contoured shape uses an inverse axisymmetric characteristic net with a prescribed centreline distribution, a 12° arc departure and a tangent segment. The cone continues at 15°. The report documents the planar and axisymmetric verification tests.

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

{limitations}
""")
