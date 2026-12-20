# PINN flow demo: hidden-pressure inference for steady flow past a cylinder

A small, tested physics-informed neural network (PINN) study in PyTorch, built to answer one
question honestly: *can a PINN recover a flow quantity that was never measured, using only sparse
velocity samples plus the governing equations?*

It has three parts, each checked against an independent reference:

1. **Warm-up: 1D viscous Burgers equation** (forward problem, Raissi et al. 2019 set-up),
   checked against the exact Cole-Hopf solution.
2. **Sanity case with an exact answer: Kovasznay flow.** Pressure is inferred from velocity
   samples and compared with the analytical pressure.
3. **Main demo: steady 2D flow past a cylinder at Re = 40.** A PINN is trained on sparse,
   optionally noisy velocity samples and the steady incompressible Navier-Stokes equations. It
   reconstructs the velocity field and infers the **unseen pressure field**, which is then
   compared with an OpenFOAM `simpleFoam` solution: field error, wall pressure coefficient and
   pressure drag. The study also measures how the error depends on the number of samples and
   the noise level.

## Results

All numbers here are copied from `results/summary.md` and `results/region_errors.json`, which
`scripts/summarize.py` and `scripts/analyze_regions.py` generate from the run outputs. Errors are
relative L2 norms; pressure errors are taken after removing the window mean (see Method).

### Main result: pressure inferred without any pressure data

![PINN vs OpenFOAM pressure and velocity](figures/cylinder_fields.png)

Steady flow past a cylinder at Re = 40, 1 000 noise-free velocity samples, three seeds:

| quantity | PINN | OpenFOAM (M3) |
|---|---|---|
| pressure field, relative L2 error | 0.54 % (0.536-0.547 %) | - |
| pressure error away from the reference's mesh-block lines (94 % of cells) | 0.26-0.28 % | - |
| u / v velocity, relative L2 error | 0.10-0.12 % / 0.28-0.29 % | - |
| pressure drag coefficient Cd_p | 1.025-1.026 | 1.027 |
| wall Cp, RMS / max error | 0.003 / 0.013-0.017 | - |

The largest pressure differences sit on the O-grid block boundaries of the *reference* mesh
(the diagonal streaks and the line x = 2 in the error map), where the OpenFOAM solution itself
changes most between meshes; see Limitations.

![Wall pressure coefficient](figures/cylinder_wall_cp.png)

### How many samples, and how much noise?

![Sensitivity to sample count and noise](figures/cylinder_sensitivity.png)

With noise-free data the pressure error is 0.54-0.62 % for N = 250 to 4 000 samples (2-3 seeds
each), 0.60-0.84 % at N = 100 and 0.84-0.88 % at N = 50 (about two samples per square diameter
of the window). Below that the method breaks down:

| N (no noise) | pressure error per seed | Cd_p per seed (ref 1.027) |
|---|---|---|
| 50 | 0.84 %, 0.88 % | 1.023, 1.022 |
| 25 | 11 % (failed), 0.59 % | 0.958, 1.026 |
| 10 | 114 %, 133 % (both failed) | -0.112, -0.187 |

Above N = 250 more samples do not lower the error: it is no longer limited by the data (a 2.5x
longer pilot run lowered it, and so does excluding the reference's mesh-block lines). Noise and sparsity
compound: with 5 % noise the pressure error is 8.1 % for N = 100 (Cd_p 0.971), 1.2-1.3 % for
N = 1 000 and 0.94 % for N = 4 000 (single seeds, except N = 1 000).

| velocity noise (% of U_inf), N = 1 000 | pressure error (2 seeds) | Cd_p (ref 1.027) |
|---|---|---|
| 0 | 0.55 % | 1.025-1.026 |
| 1 | 0.57-0.58 % | 1.026 |
| 3 | 0.83-0.90 % | 1.028-1.029 |
| 5 | 1.24-1.29 % | 1.029-1.033 |
| 10 | 2.5 % and 4.3 % | 1.033 and 1.010 |

Up to about 3 % noise the pressure error stays below 1 %; at 10 % the two seeds disagree by a
factor 1.8 and one of them misses the drag by 1.7 %. No noise-specific regularisation or
loss weighting was used.

### Unknown viscosity

With the viscosity as an extra trainable parameter (initial guess 2x the true value):

| data | nu inferred (true 0.025) | pressure error |
|---|---|---|
| N = 1 000, no noise | 0.02504 (+0.16 %) | 0.75 % |
| N = 1 000, 1 % noise | 0.02517 (+0.67 %) | 0.69 % |

### OpenFOAM reference and its mesh convergence

| mesh | cells | Cd | Cd_p (pressure part) | L_w/D | separation angle (deg from rear) | Cp front / rear |
|---|---|---|---|---|---|---|
| M1 | 26 000 | 1.5666 | 1.0268 | 2.209 | 53.79 | 1.147 / -0.552 |
| M2 | 58 500 | 1.5654 | 1.0268 | 2.241 | 53.83 | 1.148 / -0.551 |
| M3 | 104 000 | 1.5650 | 1.0270 | 2.251 | 53.85 | 1.149 / -0.551 |

Inside the PINN window the M2 and M3 fields differ by 0.07 % (u), 0.12 % (v) and 0.28 %
(pressure). The separation angle agrees with Dennis & Chang (1970, 53.8 deg) and the wake
length lies between their 2.35 and Fornberg's (1980) 2.24. The drag coefficient is a few percent
above published unconfined values (about 1.50-1.52), probably because of the 3.3 % blockage of
this domain; that was not checked with a larger domain. M3 is the reference for every PINN
comparison.

### Kovasznay flow (exact solution)

Same hidden-pressure set-up on Kovasznay flow at Re = 40 (500 velocity samples, 5 x 50 network):
pressure error 0.29 %, u 0.12 %, v 0.54 % against the analytical solution. This checks the method
without any discretisation error in the reference.

### Burgers warm-up

![Burgers solution](figures/burgers_solution.png)

Relative L2 error against the exact solution on a 256 x 100 grid: 4.70e-4 (seed 1), 4.25e-4
(seed 2) and 1.09e-2 (seed 0); median 4.7e-4. This is the same order as the 6.7e-4 that
Raissi et al. (2019) report for this set-up. Seed 0 reaches a similar training loss but stays
23x worse, which is why every result here is reported per seed.

![Burgers training history](figures/burgers_convergence.png)

### Training history (cylinder)

![Cylinder training history](figures/cylinder_convergence.png)

The pressure error was still falling when training stopped (fixed budget, see Method).


## Method

### Cylinder reference (OpenFOAM)

* `scripts/make_cylinder_case.py` uses the Re = 40 conventions from the
  [cylinder study](../Flow%20past%20cylinder/). The `simpleFoam` case uses D = 1,
  U_inf = 1, nu = 1/Re and `empty` front and back patches. The mesh is a new structured
  blockMesh O-grid: 4 graded blocks from the cylinder to the square [-2, 2]^2, 8 Cartesian
  blocks out to x in [-15, 30], y in [-15, 15] (blockage 3.3 %). Inlet: U = (1, 0);
  outlet: p = 0; top/bottom: symmetry planes; cylinder: no-slip.
* Schemes: `linearUpwind` convection, linear (central) diffusion; steady SIMPLEC (M1, M2) or
  SIMPLE with under-relaxation p 0.3 / U 0.7 (M3, on which SIMPLEC diverged), converged to
  initial residuals p < 1e-7, U < 1e-8.
* Three meshes (M1, M2, M3: 26 000, 58 500, 104 000 cells; x1.5 and x2 refinement per
  direction) give a mesh-convergence estimate of the reference error.
* OpenFOAM v2512 runs on one CPU core in the `opencfd/openfoam-default` Docker image
  (`scripts/run_openfoam.sh`). The script copies the case into the container and copies the
  results back to avoid problems with macOS bind mounts.

### PINN (cylinder)

* Network (x, y) -> (u, v, p): 6 hidden layers x 64 tanh units, inputs scaled to [-1, 1],
  Xavier initialisation.
* Window: x in [-1.5, 5], y in [-2, 2] (in diameters), which contains the whole
  recirculation bubble.
* Loss = velocity misfit at N "sensor" points + no-slip misfit at 256 wall points
  + mean squared steady Navier-Stokes residuals (x- and y-momentum, continuity) at 10 000
  collocation points (8 000 uniform in the window, 2 000 in the annulus 0.5 < r < 1 where the
  boundary layer is). All weights are 1. **No pressure value, and no inflow or outflow
  condition, is given.**
* Sensors are OpenFOAM cell centres drawn with probability proportional to cell area
  (uniform in space). Noise: independent Gaussian with standard deviation = (noise level) x U_inf
  on u and v.
* Optimiser: 10 000 Adam iterations (learning rate 1e-3 decaying exponentially to 1e-4), then
  2 000 L-BFGS iterations (strong-Wolfe line search). Float32 on the Apple-silicon GPU (MPS);
  about 15-27 min per run with two runs sharing the GPU. This budget was fixed from two pilot
  runs on the M2 mesh (`results/pilots/`): a 2.5x longer run (18 000 collocation points,
  20 000 Adam + 4 300 L-BFGS iterations) lowered the pressure error only from 0.58 % to 0.49 %.
* Evaluation on every OpenFOAM cell centre in the window. Pressure is defined only up to an
  additive constant, so pressure errors are computed after removing each field's window mean
  (`rel_l2_gauge`). For Cp the PINN pressure is shifted by the same least-squares constant.
  The pressure drag Cd_p = -(1/(0.5 U^2 D)) * integral of p n_x ds is independent of that
  constant. Wall values are compared at the first-cell-layer centres (r - R ~ 0.001-0.002 D).
* Optional `--learn-nu`: the viscosity is an extra trainable scalar (started at twice the
  true value), i.e. a parameter-identification problem.

### Burgers warm-up

u_t + u u_x = (0.01/pi) u_xx on x in [-1, 1], t in [0, 1], u(x, 0) = -sin(pi x), u(+-1, t) = 0.
100 initial/boundary points, 10 000 Latin-hypercube collocation points, 8 x 20 tanh network,
1 000 Adam iterations then L-BFGS (float64, CPU). The exact Cole-Hopf solution is evaluated
by quadrature; it agrees with an independent Fourier pseudo-spectral solver (8192 modes) to
2.4e-11 (max abs) on the 256 x 100 evaluation grid.

## How this relates to data assimilation of mean flows (and what it is not)

The cylinder case is a small instance of a common inverse problem: a quantity that is not
measured (here the pressure; optionally the viscosity) is inferred from sparse measurements of
other quantities plus the governing equations. Mean-flow data assimilation for turbulent or
reacting flows works the same way, except that the unknown is a closure term (for example an
eddy viscosity or a Reynolds-stress forcing) in the mean-flow or linearised equations.

This demo does **not** do that. It is laminar, two-dimensional, steady and non-reacting; it has
no turbulence closure, no linearised operator and no experimental data; the "measurements" are
samples of my own OpenFOAM solution. The parts that carry over are the method and the checks:
an unmeasured field and an unknown model coefficient are recovered from sparse, noisy data,
and every result is compared with an independent reference whose own error is measured.

## Limitations

* **The reference has its own error.** Between the M2 and M3 meshes the OpenFOAM pressure
  changes by 0.28 % (relative L2) in the PINN window, about half of the PINN's pressure error.
  Both the mesh-to-mesh change and the PINN-OpenFOAM difference are largest on the O-grid block
  boundaries (the diagonals and the edges of the square [-2, 2]^2), and the reference wall Cp
  has a small kink at the 45 deg block corner that does not shrink with refinement. Outside
  thin bands around those lines the PINN pressure error halves (`results/region_errors.json`).
  So the quoted pressure errors are PINN error plus some reference error; differences of a few
  tenths of a percent between runs are not meaningful.
* **Seed-to-seed spread is real.** One of three Burgers seeds is 23x worse than the median with
  the same configuration and a similar final loss; at N = 25 cylinder samples one seed fails
  and the other succeeds. Results here are reported per seed, and means use only 2-3 seeds.
* **Synthetic, uniform, 2D data.** Sensors are spread uniformly over the window and the noise
  is white Gaussian. Real data (PIV, probes) have gaps, correlated errors and 3D effects.
* **Small case, fixed budget.** One Reynolds number, one network size, one training budget,
  all loss weights equal to 1. No tuning per case.

## Reproduce

From the CFD repository root, run `cd "Pressure inference with PINNs"`. The [reference fields](data/) and [summary](results/summary.md) are included. Rebuilding the OpenFOAM cases requires Docker.

```bash
uv venv --python 3.12 .venv && VIRTUAL_ENV=.venv uv pip install -r requirements.txt
.venv/bin/python -m pytest -q                        # tests
.venv/bin/python scripts/burgers_pinn.py --seed 0     # Burgers warm-up (5-70 min here, CPU)
for L in 1 2 3; do .venv/bin/python scripts/make_cylinder_case.py --level $L \
  && bash scripts/run_openfoam.sh openfoam/cyl_Re40_M$L \
  && .venv/bin/python scripts/extract_reference.py openfoam/cyl_Re40_M$L; done
.venv/bin/python scripts/mesh_convergence.py cyl_Re40_M2 cyl_Re40_M3
bash scripts/run_sweep.sh                             # 23 cylinder PINN runs (hours, MPS)
JOBS=results/cylinder/extra_jobs.txt bash scripts/run_sweep.sh   # 8 sparse-sample runs
.venv/bin/python scripts/kovasznay_pinn.py
.venv/bin/python scripts/analyze_regions.py           # writes results/region_errors.json
.venv/bin/python scripts/summarize.py                 # writes results/summary.md
.venv/bin/python scripts/plot_burgers.py
.venv/bin/python scripts/plot_cylinder.py --baseline N1000_noise0_seed0 --noisy N1000_noise0.05_seed0
```

## Tests

`tests/` checks that

* the Burgers and Navier-Stokes residuals vanish (< 1e-10) on exact solutions (a viscous
  shock; Kovasznay flow) and do not vanish for a wrong viscosity or a perturbed pressure;
* the residual is blind to a constant pressure shift (why p is only known up to a constant);
* the Cole-Hopf quadrature is converged and matches the spectral solver;
* the OpenFOAM reader, sampler, collocation points and pressure-drag integral behave as
  intended (zero drag for the potential-flow Cp, exact value for p = 0.3 cos(theta));
* training is reproducible: the same seed gives bit-identical results on the CPU, and a
  different seed gives a different network.

## References

* M. Raissi, P. Perdikaris, G. E. Karniadakis (2019). Physics-informed neural networks: a deep
  learning framework for solving forward and inverse problems involving nonlinear partial
  differential equations. *J. Comput. Phys.* 378, 686-707.
* M. Raissi, A. Yazdani, G. E. Karniadakis (2020). Hidden fluid mechanics: learning velocity and
  pressure fields from flow visualizations. *Science* 367, 1026-1030.
* S. Cai, Z. Mao, Z. Wang, M. Yin, G. E. Karniadakis (2021). Physics-informed neural networks
  (PINNs) for fluid mechanics: a review. *Acta Mech. Sin.* 37, 1727-1738.
* L. I. G. Kovasznay (1948). Laminar flow behind a two-dimensional grid. *Proc. Camb. Phil. Soc.* 44, 58-62.
* S. C. R. Dennis, G.-Z. Chang (1970). Numerical solutions for steady flow past a circular
  cylinder at Reynolds numbers up to 100. *J. Fluid Mech.* 42, 471-489.
* B. Fornberg (1980). A numerical study of steady viscous flow past a circular cylinder.
  *J. Fluid Mech.* 98, 819-855.
