# POD and SPOD of the laminar cylinder wake (Re = 100)

A 2D laminar simulation of the flow past a circular cylinder at Re = 100 (OpenFOAM `icoFoam`), followed by proper orthogonal decomposition (POD) and spectral POD (SPOD) of 2000 velocity snapshots of the wake (400 time units, 67 shedding periods). POD and SPOD are implemented from scratch in NumPy/SciPy and checked with unit tests on synthetic data with known answers.

Main results, all from `results/*.json`:
- POD: the first mode pair holds **95.8 %** of the fluctuating kinetic energy in the wake window; pairs 3–4 and 5–6 hold 2.8 % and 1.3 % and oscillate at 2 and 3 times the shedding frequency.
- SPOD: the leading eigenvalue peaks at the shedding frequency, **St = 0.1707** (sub-bin estimate; nearest bin 0.1660 at ΔSt = 0.0098), against **St = 0.1706** from the lift coefficient. At St, 2St and 3St the leading SPOD mode carries more than 99.999 % of the energy of its frequency and lies in the span of POD pairs 1–2, 3–4 and 5–6.
- The simulated St, mean C_D and C_L rms are 3.5 %, 7 % and 16 % above the reference values of Qu et al. (2013). The domain is compact and only one mesh was run, so these force coefficients are not reference quality (see [Limitations](#limitations)).

## What is in this folder

| Path | Contents |
|---|---|
| `case/openfoam_case.py` | Mesh conversion, case set-up and the two solver phases (OpenFOAM v2512 in Docker) |
| `case/mesh_builder.py` | gmsh geometry and mesh, reused from the earlier `Flow past cylinder` study (only the docstring changed) |
| `podspod/pod.py` | Snapshot POD with a weighted inner product (thin SVD or method of snapshots) |
| `podspod/spod.py` | SPOD, Welch estimator after Towne, Schmidt & Colonius (2018) |
| `podspod/foam_io.py` | Small reader for OpenFOAM ASCII/binary volume fields |
| `scripts/` | Snapshot extraction, force/Strouhal analysis, POD run, SPOD run (all figures) |
| `tests/` | pytest checks on synthetic data with known answers |
| `results/*.json` | Every number quoted below, written by the scripts |
| `results/mean_field_Re100.npz` | Time-averaged U and p on all 45,484 cells (cell centres, cell areas), t = 200–600, for mean-flow analyses |
| `figures/` | Figures written by the scripts |
| `run_all.sh` | Full pipeline, tests first |

The POD and SPOD code uses only NumPy and SciPy. No modal-decomposition library is used.

## Case set-up

| Item | Value |
|---|---|
| Flow | 2D incompressible, laminar, Re = U∞D/ν = 100 (D = 1, U∞ = 1, ν = 0.01) |
| Solver | OpenFOAM v2512 `icoFoam` (PISO, 2 correctors, 1 non-orthogonal corrector), Docker image `opencfd/openfoam-default:2512` |
| Domain | 8D upstream, 25D downstream, ±10D lateral (5 % blockage); one cell thick in z with `empty` front/back |
| Mesh | gmsh, 45,484 cells (triangular prisms): D/40 on the wall (128 faces around the cylinder), D/12 in the wake box −2 ≤ x/D ≤ 15, \|y/D\| ≤ 2.5 |
| BCs | inlet U = (1, 0); outlet p = 0, zero-gradient U; slip on top/bottom; no-slip cylinder |
| Schemes | second-order backward time stepping, `linearUpwind` convection, Δt = 0.005 (maximum Courant number 0.98 during sampling) |
| Run | start-up t = 0 → 200 (discarded); sampling t = 200 → 600 with a full-field snapshot every 0.2 time units (2000 snapshots); Cl and Cd logged every step |
| Analysis window | −1 ≤ x/D ≤ 15, \|y/D\| ≤ 3: 39,124 of the 45,484 cells, so 78,248 values (u′, v′) per snapshot |

The mesh is the "medium" mesh of the earlier study, regenerated with the same `mesh_builder.py`. No new mesh-convergence study was done here (see Limitations).

## Methods

**State and inner product.** Each snapshot is q = (u′, v′) at the window cell centres, with the long-time mean removed. The inner product is weighted by cell area A_i:
(q₁, q₂)_W = Σᵢ Aᵢ (u₁u₂ + v₁v₂)ᵢ. This is twice the fluctuating kinetic energy integrated over the window, so it is independent of how fine the mesh is locally. Both decompositions work directly on the unstructured cell data. Interpolation to a uniform grid is used only for plotting.

**POD** (`podspod/pod.py`). Thin SVD of W^½X′/√n_t, or equivalently the n_t × n_t method of snapshots. The modes are W-orthonormal, the eigenvalue λ_k is the time-averaged energy of mode k, and the temporal coefficients are a_k(t) = φ_kᵀ W q′(t). The vorticity of each mode is obtained by projecting the OpenFOAM vorticity snapshots on a_k: ω_k = ⟨a_k ω′⟩ / λ_k. This equals the curl of the velocity mode because the curl is linear.

**SPOD** (`podspod/spod.py`), following Towne, Schmidt & Colonius (2018), Sec. 3:
1. Split the 2000 snapshots into blocks of N_fft = 512 (102.4 time units, about 17 shedding periods) with 50 % overlap, giving 6 blocks.
2. Apply a Hann window and take the DFT of each block.
3. At each frequency, solve the 6 × 6 eigenproblem Q̂ᴴ W Q̂ θ = λ θ and form the modes ψ = Q̂ θ / √λ.

The Fourier coefficients use the one-sided `scipy.signal.welch` density scaling, so the eigenvalues are a power spectral density. Frequency resolution is ΔSt = 1/(512 × 0.2) = 0.00977. The Nyquist limit is St = 2.5.

## Validation of the implementation (pytest)

`python -m pytest` runs 15 checks in a few seconds. All pass:

| Test | What it checks |
|---|---|
| `test_pod.py` (6) | A field built from 3 known orthogonal modes with energies 5 : 2 : 0.5 is recovered (modes to 1e-10, energies to 1e-10) by both the thin SVD and the method of snapshots; the modes are W-orthonormal and the eigenvalues sum to the mean energy; both methods agree on a random field; the explicit rank-r reconstruction error equals √(1 − Σλ_k/Σλ); a travelling wave cos(kx − ωt) gives one mode pair of equal energy π/2 each with a circular phase portrait. |
| `test_spod.py` (7) | For one degree of freedom the SPOD eigenvalue equals `scipy.signal.welch` (rtol 1e-10); the eigenvalue sum equals the W-weighted sum of Welch spectra; Parseval (Σ_f Σ_j λ_j Δf equals the windowed block energy); the modes are W-orthonormal; two travelling waves in noise give peaks at the injected bins, λ₁ > 100 λ₂ there, mode shapes e^{−ikx} with overlap 1 ± 1e-3 and energies within 2 %; projecting a linear function of the data (a derivative) gives that function of the modes; the sub-bin peak estimate. |
| `test_foam_io.py` (2) | Reading ASCII and binary OpenFOAM scalar and vector fields, including `uniform` values. |

## Results

### Forces and shedding frequency (t = 200 → 600)

![Lift and drag coefficients](figures/Re100_forces.png)

The drag axis is cut at the top because the impulsive start gives a very large drag at t → 0. The lift amplitude is within 0.1 % of its final value from t ≈ 100 onwards. Only t > 200 is used below.

| Quantity | This run | Williamson (1989), eq. (6) | Qu et al. (2013), Table 3 | Park et al. (1998)* |
|---|---|---|---|---|
| St from C_L zero crossings (67 periods) | **0.1706** | 0.1643 | 0.1649 | 0.165 |
| Mean C_D | **1.409** | – | 1.317 | 1.33 |
| C_L rms | **0.258** | – | 0.2224 | 0.235 |
| C_L amplitude | 0.366 | – | – | – |
| C_D oscillation amplitude | 0.011 | – | – | – |

\* as quoted in Qu et al. (2013), Table 1.

The flow is periodic to high accuracy:
- the shedding period varies by 4 × 10⁻⁶ of its mean over the 67 periods;
- the C_L amplitude is 0.3658 in both the first and the last fifth of the window;
- C_D oscillates at 2.00 × the lift frequency;
- an FFT of C_L (Hann window, zero-padded, parabolic peak interpolation) gives the same St, 0.1706.

Relative to Qu et al. (2013), St is +3.5 %, mean C_D +7.0 % and C_L rms +16 %. Relative to Williamson's experimental fit, St is +3.8 %. See [Limitations](#limitations).

### POD

![POD energy and reconstruction error](figures/Re100_pod_energy.png)

| Modes | Energy fraction | Frequency of the temporal coefficients |
|---|---|---|
| 1, 2 | 48.61 % + 47.16 % = **95.77 %** | St = 0.1706 (shedding) |
| 3, 4 | 1.40 % + 1.39 % = 2.79 % | 0.3413 = 2 St |
| 5, 6 | 0.67 % + 0.67 % = 1.34 % | 0.5119 = 3 St |
| 1–6 | 99.90 % cumulative | |

- The modes come in pairs of nearly equal energy, one pair per harmonic. The two temporal coefficients of a pair are a quarter period apart, so each pair describes a travelling wave. The two energies would be exactly equal only for a pure travelling wave of constant amplitude.
- The rank-r reconstruction error, computed by explicitly reconstructing the 2000 snapshots, agrees with √(1 − Σλ_k/Σλ) to the printed digits:
  - r = 2: 0.206
  - r = 6: 0.032
  - r = 10: 0.0059
  - r = 20: 1.6 × 10⁻⁴
- The first 20 modes are W-orthonormal to 7 × 10⁻¹¹.

![POD modes](figures/Re100_pod_modes.png)

In the fundamental pair (modes 1–2), v′ and ω′ are symmetric about the wake centreline y = 0 and u′ is antisymmetric. The 2St pair (modes 3–4) has the opposite symmetry, and the 3St pair (modes 5–6) again matches the fundamental.

![POD temporal coefficients and phase portraits](figures/Re100_pod_coefficients.png)

The a₁–a₂ phase portrait is a circle (one limit cycle). The a₁–a₃ portrait is a 1:2 Lissajous curve (here a figure-eight), because modes 3–4 oscillate at twice the shedding frequency.

### SPOD

![SPOD spectrum](figures/Re100_spod_spectrum.png)

| Block length N_fft | Blocks | ΔSt | Peak bin | Sub-bin peak estimate | vs St from C_L |
|---|---|---|---|---|---|
| 256 | 14 | 0.0195 | 0.1758 | 0.1703 | −0.18 % |
| **512** | **6** | **0.0098** | **0.1660** | **0.1707** | **+0.02 %** |
| 1024 | 2 | 0.0049 | 0.1709 | 0.1706 | −0.01 % |

The sub-bin estimate fits a parabola through log λ₁ at the peak bin and its two neighbours.

- **Peak location.** With N_fft = 512 the SPOD peak falls in bin St = 0.1660, the bin closest to 0.1706. A Welch spectrum of C_L with identical settings peaks in the same bin.
- **Low rank.** At the bins nearest St, 2St and 3St:
  - the leading eigenvalue carries more than 99.999 % of the energy of that frequency;
  - λ₁/λ₂ is at least 8.7 × 10⁶;
  - 94 % of the total SPOD energy lies in the three bins around the shedding peak.
- **Agreement with POD.** For a periodic flow, SPOD and POD should find the same structures. The leading SPOD mode at St, 2St and 3St lies in the span of POD modes 1–2, 3–4 and 5–6: 1.00000, 0.99998 and 0.99987 of its norm is captured.

![SPOD modes](figures/Re100_spod_modes.png)

## Limitations

- **One case.** 2D, laminar, a single Reynolds number (100), a single mesh and a single time step. No mesh-, time-step- or domain-convergence study was done in this folder.
- **Force coefficients and St are above the reference values** (St +3.5 %, mean C_D +7.0 %, C_L rms +16 % relative to Qu et al. (2013)). The domain is compact: inlet 8D upstream, outlet 25D downstream and slip walls at ±10D (5 % blockage). Behr et al. (1995) found that walls at ±8D raise St and C_D by only about 1 % relative to ±16D, so lateral blockage alone does not explain the difference. The upstream distance and the near-wall resolution (D/40, 128 faces around the cylinder) are possible contributors but were not tested. The POD/SPOD results are internally consistent with the simulated flow; they are not a claim of reference-quality force coefficients.
- **SPOD statistics.** With N_fft = 512 the frequency resolution is ΔSt = 0.0098, and each eigenvalue is estimated from only 6 blocks. The flow is periodic, so the spectrum consists of sharp lines broadened by the Hann window rather than a broadband spectrum. The SPOD peak is a consistency check of the pipeline against the lift signal, not an independent high-precision Strouhal measurement.
- **Window.** POD/SPOD use the window −1 ≤ x/D ≤ 15, |y/D| ≤ 3 and an area-weighted velocity inner product. Energy fractions depend on both choices. The far-wake structures are cut off at x/D = 15.
- **Earlier study in this repository.** The `Flow past cylinder` report quotes St = 0.1607 and C_D = 1.294 at Re = 100 from an 80-time-unit run. Its lift signal saturates only near the end of that run, so those statistics include the start-up transient. The values here come from t > 200 only. By then the lift amplitude had saturated: it differs by less than 0.1 % between t = 100–125 and t = 175–200.

## Reproduce

```bash
python3 -m pip install -r requirements.txt   # numpy, scipy, matplotlib, pytest, gmsh
./run_all.sh                                 # needs Docker; solver about 2.4 h (start-up) + 5 h (sampling) wall time on one core of a shared machine; about 9 GB of raw output
```

Raw OpenFOAM output (`runs/`) and the extracted snapshot arrays (`data/`) are not committed because of their size. `results/*.json` and `figures/` are the committed outputs of the scripts.

## References

- A. Towne, O. T. Schmidt & T. Colonius (2018). Spectral proper orthogonal decomposition and its relationship to dynamic mode decomposition and resolvent analysis. *J. Fluid Mech.* 847, 821–867.
- L. Sirovich (1987). Turbulence and the dynamics of coherent structures. Part I: Coherent structures. *Q. Appl. Math.* 45, 561–571 (method of snapshots).
- P. D. Welch (1967). The use of fast Fourier transform for the estimation of power spectra. *IEEE Trans. Audio Electroacoust.* 15, 70–73.
- C. H. K. Williamson (1989). Oblique and parallel modes of vortex shedding in the wake of a circular cylinder at low Reynolds numbers. *J. Fluid Mech.* 206, 579–627. Eq. (6), St–Re fit for parallel shedding, 49 < Re < 178.
- L. Qu, C. Norberg, L. Davidson, S.-H. Peng & F. Wang (2013). Quantitative numerical analysis of flow past a circular cylinder at Reynolds number between 50 and 200. *J. Fluids Struct.* 39, 347–370. Table 3 (Re = 100, domain size 120D) and Table 2 (domain-size effect).
- J. Park, K. Kwon & H. Choi (1998). *KSME Int. J.* 12, 1200–1205. Values as quoted in Qu et al. (2013), Table 1; the original was not consulted.
- M. Behr, D. Hastreiter, S. Mittal & T. E. Tezduyar (1995). Incompressible flow past a circular cylinder: dependence of the computed flow field on the location of the lateral boundaries. *Comput. Methods Appl. Mech. Engrg.* 123, 309–316.
