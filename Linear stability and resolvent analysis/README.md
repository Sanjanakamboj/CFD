# Local linear stability and resolvent analysis of parallel shear flows

A small, tested Python code (NumPy/SciPy only) for the **local** (parallel-flow) linear dynamics of free shear flows:

- **Orr–Sommerfeld** (viscous) and **Rayleigh** (inviscid) eigenvalue problems on a Chebyshev grid. The grid uses an algebraic map onto the unbounded domain −∞ < y < ∞.
- **Temporal** analysis (complex ω at real α). **Spatial** analysis (complex α at real ω), solved two independent ways: companion linearisation and secant iteration on ω(α).
- **Absolute/convective** character from the saddle point of ω(α), checked with a Briggs–Bers pinch test.
- **Linearised Navier–Stokes** in primitive variables (u, v, p), with the **resolvent** (input–output) gain σ₁(ω) computed by SVD in the kinetic-energy norm, plus the optimal forcing and response shapes.

It is validated on the hyperbolic-tangent mixing layer and plane Poiseuille flow, then applied to the Monkewitz (1988) family of model wakes and, station by station, to the time-averaged wake of a circular cylinder at Re = 100 taken from a companion DNS. Every number below is written by the scripts to `results/*.json`. The 24 pytest checks in `tests/` re-compute the benchmarks.

---

## Key results

### 1. Benchmarks

| Case | Published value | This code | Agreement |
|---|---|---|---|
| Plane Poiseuille flow, Re = 10⁴, α = 1: phase speed c (Orr–Sommerfeld) | 0.23752649 + 0.00373967i (Orszag 1971) | 0.2375264888 + 0.0037396706i | all 8 published digits |
| Same case, primitive-variable LNS operator | same | 0.2375264888 + 0.0037396706i | all 8 digits |
| tanh mixing layer U = ½(1 + tanh y), temporal: max growth rate ω_i and its wavenumber α | 0.0949 at α = 0.4446 (Michalke 1964) | 0.0948511 at α = 0.44492 | ω_i agrees to the 3 published significant figures. α_max differs by 3 × 10⁻⁴; the maximum is flat, and ω_i(0.4446) differs from the maximum by only 4 × 10⁻⁸ |
| Same profile, spatial: complex α at frequency β = 0.2067 | α = 0.4031 − 0.2284i (Michalke 1965) | α = 0.403152 − 0.228424i | −α_i agrees to 4 digits; α_r differs by 5 × 10⁻⁵ |
| Same profile, spatial: maximum −α_i over all real ω | quoted at β = 0.2067 (Michalke 1965) | −α_i = 0.228466 at ω = 0.20877 (α_r = 0.40945) | growth rate within 7 × 10⁻⁵; the converged maximum lies at a 1 % higher frequency |
| U = 1 + R tanh y, absolute/convective threshold R_t, with R = ΔU/2Ū | 1.315 (Huerre & Monkewitz 1985) | 1.3157 (spread 2 × 10⁻⁵ over N = 64–128) | 0.05 %; U₂/U₁ = −0.136 at R_t |

The spatial maximum above corresponds to St_θ = fθ/Ū = 0.0332, with θ the momentum thickness.

**Provenance of the reference values.**
- **Huerre & Monkewitz (1985):** R_t = 1.315 and the definition of R were read in the paper's abstract (J. Fluid Mech. 159).
- **Orszag (1971) and Michalke (1964, 1965):** these are the widely used benchmark numbers. The original papers are behind a paywall and **were not re-checked line by line in this project**.
- **Monkewitz (1988) wake profile:** the formula in section 2 is the family as recalled from the literature (structure U = 1 − Λ + 2ΛF(y)); it was not re-checked against the original paper.

The agreement shown above is strong independent evidence for the benchmark values, but it is not a citation check.

### 2. Model wake (Monkewitz 1988 family, sinuous mode)

The profile is U(y) = 1 − Λ + 2Λ/(1 + sinh^{2N}(y·asinh 1)). Velocities are scaled by Ū = (U_c + U_∞)/2 and y by the half-width b. Λ < 0 is a wake; Λ < −1 means reverse flow on the centre line. The Reynolds number is Re = Ūb/ν. The Strouhal number is St₂b = f·2b/U_∞ = ω/(π(1 − Λ)).

| Quantity (inviscid unless stated, N = 1) | Value |
|---|---|
| Temporal max growth, Λ = −0.5 | ω_i b/Ū = 0.14173 at αb = 0.7953. It scales exactly with \|Λ\|; the factor 2 between Λ = −0.5 and Λ = −1 is tested |
| Temporal max growth, Λ = −1, Re = 100 | ω_i b/Ū = 0.2718 at αb = 0.769 (inviscid: 0.2835 at 0.795) |
| Sinuous vs varicose, Λ = −1, αb = 0.8 | ω_i = 0.283 (sinuous) vs 0.030 (varicose) |
| Spatial max growth, Λ = −0.5 (convectively unstable) | −α_i b = 0.1875 at ωb/Ū = 0.934, i.e. **St₂b = 0.198** |
| Spatial max growth, Λ = −0.8 | −α_i b = 0.458 at ωb/Ū = 0.991, i.e. **St₂b = 0.175** |
| **Convective → absolute transition** | **Λ_crit = −0.90383**: centre-line velocity U_c/U_∞ = 0.051, so no reverse flow is needed. Identical to 10⁻¹⁰ at N = 96 and 128 |
| Absolute frequency at the transition | ω₀,r b/Ū = 0.988, i.e. **St₂b = 0.165** |
| Pinch check (Briggs–Bers) | passed at Λ = −1 (absolutely unstable) and Λ = −0.8 (convectively unstable) |
| Viscous Λ_crit | −0.939 (Re = 50), −0.920 (100), −0.912 (200), −0.908 (400); tends to the inviscid value |
| Λ_crit for steeper shear layers | −0.837 (N = 2), −0.865 (N = 4); see the note below |

**Note on N = 2 and N = 4.** A direct start from a guess at N = 2 converges onto a different, non-pinching saddle. The N = 2 and N = 4 values were therefore obtained by following the N = 1 saddle continuously in N at Λ = −1, then in Λ. Λ_crit(N) varies smoothly over N = 1–4 in steps of 0.25. The pinch test was run at Λ = −1 only, and other saddles were not searched for.

These wake values were **not compared with Monkewitz (1988)**, whose figures were not available to us.

### 3. Local resolvent analysis (wake Λ = −0.5, N = 1, Re = 100)

The profile is temporally unstable: the most unstable mode is at αb = 0.744, with ω = 0.8067 + 0.1297i. The resolvent is therefore evaluated at z = ω + iβ with a discount β = 0.2. This exceeds every growth rate on the α grid; the same device is used by Yeh & Taira (2019).

| Check | Result |
|---|---|
| Peak of σ₁(ω) at α* = 0.744 | ω = 0.8057, vs the sinuous eigenmode's ω_r = 0.8067 (0.1 %) |
| Peak gain | σ₁ = 17.63. N = 80 and N = 120 agree to 11 significant digits. σ₁/σ₂ = 3.0 at the peak |
| Ridge of the gain map σ₁(α, ω) | follows the sinuous eigenmode's dispersion curve ω_r(α) (Fig. 6a) |
| Optimal response vs eigenmode, energy-norm alignment | 0.993 at β = 0.2; 0.9998 at β = ω_i + 0.01 |
| Optimal forcing vs adjoint ("forcing") mode | 0.993 at β = 0.2; 0.9998 at β = ω_i + 0.01 |
| Forcing vs response alignment | 0.86. The difference between the two is the non-normality |
| Resolvent pole at the eigenvalue | σ₁·\|z − ω_k\| → 1.35243 as z → ω_k. This equals the eigenvalue condition number κ_k = 1.35244, computed independently from the left and right eigenvectors (relative difference 2 × 10⁻⁶) |
| Lower bound σ₁ ≥ 1/dist(z, spectrum) | holds at all 221 wake and 201 Poiseuille frequencies tested |
| Secondary maximum of σ₁ | at ω ≈ α*U_∞ = 1.117: the free-stream continuous spectrum, not a discrete mode |
| Stable, non-normal reference: Poiseuille flow, Re = 2000, α = 1 (max ω_i = −0.0198) | σ₁,max = 175.9 at ω = 0.315, while 1/dist = 50.0 there. Non-normal amplification is a factor of 3.5 beyond eigenvalue proximity (cf. Trefethen et al. 1993; Schmid & Henningson 2001) |

### 4. Time-averaged cylinder wake at Re_D = 100 (local analysis of a DNS mean flow)

**Input.** The time-averaged velocity of a 2D DNS of the flow past a circular cylinder at Re_D = U∞D/ν = 100, from a companion project by the same author:
- **Run:** OpenFOAM, 45 484 cells; mean of 2000 snapshots over tU∞/D = 200–600 (about 68 shedding periods).
- **Measured shedding frequency of the same run:** St = fD/U∞ = 0.1706, from zero crossings of the lift coefficient; an FFT gives the same value.
- **Caveat:** that St is 3.5–3.8 % above common reference values. The companion project attributes this to its compact domain (inlet 8D upstream, slip walls at ±10D, outlet 25D), but the cause has not been isolated. The comparison below is therefore with the **same run**, not with the literature.
- **Availability:** this folder includes [saved results](results/) for the cylinder wake. Repeating this part requires the separate DNS mean field.

**Per-station method.** At each station x/D = 0.625 … 4:
- **Profile.** The profile ū(y) is interpolated from the cell centres and symmetrised; before symmetrisation its asymmetry is at most 0.5 % of U∞. It is then smoothed with a GCV spline.
- **Operator.** The LNS operator at Re_D = 100 is built on a mapped Chebyshev grid (N = 96, |y| ≤ 8, points clustered in |y| ≲ 1; see Method).
- **Mode and saddle.** Only the sinuous mode is analysed. The saddle point is continued outward from x/D = 1.25, and a pinch check is run at every station.

| Quantity | Result |
|---|---|
| End of the mean recirculation bubble (centre-line ū = 0) | x/D = 1.86 |
| Absolutely unstable region (ω₀,i > 0, pinch check passed) | from the first station analysed, x/D = 0.625, to x_ca/D = 1.94 (linear interpolation; Λ ≈ −0.94 there) |
| Maximum absolute growth rate | ω₀,i D/U∞ = 0.219 at x/D = 1.25, where St₀ = ω₀,r/2π = 0.1636 |
| Local absolute frequency St₀ in the absolutely unstable region | 0.163–0.168 for 1.0 ≤ x/D ≤ 1.875. It rises to 0.190 at x/D = 0.625, where the mean flow is least parallel |
| Leading-order global-mode estimate: ω_g = ω₀(X_s) with dω₀/dX = 0 (Chomaz, Huerre & Redekopp 1991). ω₀(x) is fitted with cubic and quartic polynomials over 0.625 ≤ x/D ≤ 2.5 and continued to complex X | X_s/D = 1.21 + 0.07i (cubic) and 1.25 + 0.05i (quartic); **St_g = 0.1638 and 0.1634** |
| Comparison with the shedding frequency of the same DNS (St = 0.1706) | St_g is **4.0–4.2 % low**. St₀ at x_ca is 2.2 % low |
| Growth rate of that estimate | ω_g,i D/U∞ ≈ +0.22. The local theory therefore predicts a strongly unstable global mode, whereas the mean flow of saturated shedding is close to marginal (global analysis: Barkley 2006). **Only the frequency is meaningful here** |
| Downstream of x_ca | convectively unstable. At x/D = 3 the saddle found fails the pinch check, so no absolute frequency is reported beyond x/D = 2.5 |
| Numerical sensitivity | N = 96 vs 128: St₀ agrees within 5 × 10⁻⁵ at every station. Domain \|y\| ≤ 6 instead of 8, or mapping L = 1.5 instead of 1: within 6 × 10⁻⁵. St_g changes by at most 1.2 × 10⁻⁴ |

**What this shows and what it does not.**
- **Shown:** the time-averaged wake has a pocket of local absolute instability that ends just behind the mean recirculation bubble. Its local absolute frequency there is within a few per cent of the DNS shedding frequency.
- **Contrast with Barkley (2006):** his global analysis of the mean flow found an eigenfrequency that tracks the shedding frequency almost exactly, and a marginally stable mean flow.
- **Not shown:** this local, leading-order analysis recovers the frequency only to about 4 %, and does not recover the marginal growth rate. Weakly non-parallel theory is not expected to be accurate this close to the body at Re = 100, where the mean flow changes over less than one diameter.
- **Scope:** only one Reynolds number and one DNS were analysed.

---

## Figures

| | |
|---|---|
| ![](figures/fig01_mixing_layer_validation.png) | **Fig. 1** Temporal and spatial growth of the tanh mixing layer, with Michalke's maxima marked. |
| ![](figures/fig02_grid_convergence.png) | **Fig. 2** Spectral convergence. The error vs N = 256 falls from about 10⁻³ at N = 16 to below 10⁻¹¹ at N = 128 for both quantities. |
| ![](figures/fig03_mixing_layer_absolute.png) | **Fig. 3** (a) Absolute growth rate ω₀,i(R) crossing zero at R_t = 1.3157. (b) Pinch check: the α⁺ and α⁻ spatial branches meeting at the saddle come from opposite half-planes. |
| ![](figures/fig04_wake_growth.png) | **Fig. 4** Wake profiles, temporal growth of the sinuous mode, and spatial growth vs St₂b. |
| ![](figures/fig05_wake_absolute.png) | **Fig. 5** Wake absolute growth rate vs Λ (inviscid; viscous thresholds marked) and the pinch check at Λ = −1. |
| ![](figures/fig06_resolvent_gain.png) | **Fig. 6** (a) Discounted gain map σ₁(α, ω), with the sinuous eigenmode branch overlaid. (b) σ₁, σ₂ and 1/dist at the most unstable α. |
| ![](figures/fig07_resolvent_modes.png) | **Fig. 7** Optimal response vs the eigenmode, and optimal forcing vs the adjoint mode. |
| ![](figures/fig08_resolvent_pole_nonnormal.png) | **Fig. 8** (a) Pole residue → eigenvalue condition number. (b) Stable non-normal Poiseuille case: σ₁ vs 1/dist. |
| ![](figures/fig09_cylinder_mean_flow.png) | **Fig. 9** Time-averaged cylinder wake, Re = 100. (a) Mean profiles. (b) Local absolute growth rate; open circles mark saddles that failed the pinch check. (c) Local absolute frequency vs the DNS shedding frequency, with the global-mode estimate (star). |

---

## Method

**Normal modes.** Disturbances have the form q′ = q̂(y) e^{i(αx − ωt)}, so ω_i > 0 means temporal growth and α_i < 0 means spatial growth downstream.

**Orr–Sommerfeld / Rayleigh** (`lsr/stability.py`). The equation is (αU − ω)(D² − α²)φ − αU″φ = (iRe)⁻¹(D² − α²)²φ.
- **Discretisation.** Chebyshev–Gauss–Lobatto collocation (Trefethen 2000), with the algebraic map y = Lξ/√(1 − ξ²) (Grosch & Orszag 1977).
- **Boundary conditions.** Rayleigh: φ = 0 at y = ±∞, built in. Orr–Sommerfeld: φ = φ_ξ = 0, imposed by row replacement.
- **Temporal problem.** A generalised eigenproblem A φ = ω B φ.
- **Spatial problem.** A cubic (Rayleigh) or quartic (Orr–Sommerfeld) polynomial eigenproblem in α, solved by companion linearisation. It is cross-checked against secant iteration on the temporal branch ω(α) = ω_target; the two agree to 10⁻¹³.

**Absolute/convective** (`LocalStability.saddle`, `pinch_check`).
- **Saddle point.** Newton iteration for dω/dα = 0 on the analytically continued temporal branch, using 5-point complex finite differences.
- **Pinch check.** The two spatial roots that coalesce at the saddle are followed up the line ω = ω₀,r + is to a value of s above the maximum temporal growth rate. The saddle is accepted as a pinch point if the two roots end in opposite α half-planes (Briggs–Bers; Huerre & Monkewitz 1990).

**Linearised Navier–Stokes and resolvent** (`lsr/lns.py`).
- **Equations.** The primitive variables (u, v, p) satisfy (−iωE + L)q = Bf, with u = v = 0 at the boundaries. On the unbounded domain the far-field condition is p → 0. At ±∞ the mapped continuity equation would duplicate u = 0 and make the matrix pencil singular, so it is replaced by p = 0 there.
- **Resolvent gain.** As in resolvent (input–output) analysis of shear flows (e.g. McKeon & Sharma 2010), the resolvent is R(ω) = C(−iωE + L)⁻¹B. Its gain is σ₁ = ‖W^{½}RW^{−½}‖₂, where W holds the Clenshaw–Curtis weights of the mapped grid. The energy norm is therefore ∫(|u|² + |v|²) dy.
- **Adjoint modes and condition numbers.** These come from the left eigenvectors y_k. Near a pole the resolvent is rank one, R ≈ (Cq_k)(y_kᴴB·)/(−i(z − ω_k) y_kᴴEq_k). This identity is what the pole and alignment checks test. When one mode dominates the resolvent like this, the optimal response approximates the eigenmode; Beneddine et al. (2016) discuss the conditions for this in mean-flow analysis.

**Mean-flow profiles** (`lsr/meanflow.py`, `scripts/04_cylinder_mean_flow.py`).
- **Grid.** Profiles from a computed flow live on a finite domain |y| ≤ Y, with u = v = 0 at y = ±Y. A plain Chebyshev grid on [−Y, Y] clusters its points at ±Y, not in the shear layers. In this wake the shear layers sit at |y| ≈ 0.65 and have vorticity thickness 0.34–0.8 D, so the plain grid converged slowly: at x/D = 0.75, St₀ = 0.1751 at N = 96 and 0.1799 at N = 160 (`--grid interval`). The default is therefore a finite version of the algebraic map, y = Lξ/√(1 − ξ² + (L/Y)²). It places half the points in |y| ≲ L and reaches St₀ = 0.1800 at N = 64–128.
- **Derivatives.** Only U and U′ enter the LNS operator; U″ of the smoothed data is never needed.
- **Global-mode estimate.** The complex X_s is the root of dω₀/dX = 0 for the fitted polynomials nearest the station of maximum ω₀,i.

## Tests (`python3 -m pytest`, 24 checks plus 1 opt-in, about 20 s)

- **Discretisation:** spectral derivatives and quadrature on the mapped grid; analytic profile derivatives vs finite differences.
- **Grid convergence:** spectral; error below 10⁻¹¹ at N = 96.
- **Mapping parameter:** results insensitive to L, within 10⁻¹⁰.
- **Exact symmetries:** the Galilean shift and c_r = ½ for the tanh profile; the linear |Λ| scaling of inviscid wake growth.
- **Spatial solvers:** companion linearisation = secant iteration.
- **Benchmarks:** Orszag (Orr–Sommerfeld and LNS); Michalke temporal maximum and spatial point; Huerre–Monkewitz R_t. Orr–Sommerfeld tends to Rayleigh monotonically as Re → ∞.
- **Operator consistency:** LNS eigenvalues = Orr–Sommerfeld eigenvalues on the wake (10⁻⁹).
- **Resolvent:** resolvent pole at the eigenvalue; pole residue = eigenvalue condition number; gain peak at ω_r with optimal shapes aligned to the direct and adjoint modes (> 0.999); σ₁ ≥ 1/dist for stable Poiseuille flow.
- **Wake threshold:** Λ_crit = −0.90383, with the pinch check.
- **Mean-flow pipeline** (`lsr/meanflow.py`): a wake profile is extracted and smoothed from synthetic scattered, noisy cell data; its LNS growth rates reproduce those of the analytic profile to 5 × 10⁻³.
- **Mapped finite grid:** endpoints at ±Y; derivative and quadrature of a function with 0.1-thick layers at y = ±0.5 (derivative error below 10⁻⁴ at N = 128, where the plain grid's error is O(1)).
- **Section 4 post-processing:** the complex-X saddle and the zero crossing x_ca are recovered exactly from a known cubic ω₀(X); bubble-closure detection on a synthetic field.
- **Opt-in regression** (skipped unless `LSR_CYLINDER_NPZ` points to the DNS mean field): re-solves the seed station of section 4.

## Reproduce

From the CFD repository root, run `cd "Linear stability and resolvent analysis"`.

```bash
python3 -m pip install -r requirements.txt
./run_all.sh          # tests, then scripts 01–03 (about 5 min on one laptop core)
```

Section 4 takes about 20 minutes and requires the separate DNS mean field. Replace `path/to/mean_field_Re100.npz` with the path to that file.

```bash
python3 scripts/04_cylinder_mean_flow.py path/to/mean_field_Re100.npz --st 0.17063 --seed 1.25 \
    --guess 1.5585221357760406,-0.7901477872816918,1.0282805565166149,0.21903860843653344
```

## Limitations (read before quoting)

- **Local, parallel-flow theory only.**
  - **Base flows.** Sections 1–3 use model profiles. Section 4 uses a computed mean flow, but treats it station by station as if it were parallel.
  - **No global analysis.** Non-parallel effects enter only through the leading-order saddle-point criterion, and no global modes are computed (cf. the global mean-flow analysis of Barkley 2006). Frequency selection based on the unperturbed base flow (Pier 2002) is not attempted.
  - **Model-wake frequency.** The absolute frequency St₂b = 0.165 at the transition in section 2 is a property of the model profile, not a predicted cylinder-shedding frequency.
- **Section 4 rests on one DNS.** Its shedding frequency is itself above common reference values (see section 4), and its mean field came from a companion study.
- **Temporal-frame resolvent at fixed real α.** This is not a spatial, one-way or global resolvent. Because the profiles are unstable, the gains depend on the discount β. Only peak locations, shapes and the pole structure are meaningful, not absolute gain levels.
- **Physics not modelled.** The model is 2D (no spanwise wavenumber), incompressible and constant-density, with molecular viscosity only. There is no eddy-viscosity model and no density or temperature variation, so heat-release effects of reacting jets are absent, and there is no compressibility or acoustics.
- **Inviscid near-neutral modes are excluded.** The critical-layer singularity makes them unreliable, so curves stop at αb ≤ 0.95 (mixing layer) and αb ≤ 1.55 (wake).
- **Continuous spectrum.** On the unbounded domain the free-stream continuous spectrum is represented by discretised modes that depend on N and L. It appears as the secondary σ₁ maximum at ω ≈ αU_∞.
- **Pinch test.** This is the standard vertical-line check, not a full deformation of the Bromwich contour. For N = 2 and 4, the saddle was found by continuation only (see section 2).
- **Unchecked reference values.** The Michalke and Orszag values are the commonly quoted ones and were not re-read in the original papers (see Provenance). The Monkewitz (1988) wake thresholds were not available for comparison.

## References

- Barkley, D. 2006 Linear analysis of the cylinder wake mean flow. *Europhys. Lett.* 75, 750–756.
- Beneddine, S., Sipp, D., Arnault, A., Dandois, J. & Lesshafft, L. 2016 Conditions for validity of mean flow stability analysis. *J. Fluid Mech.* 798, 485–504.
- Bridges, T. J. & Morris, P. J. 1984 Differential eigenvalue problems in which the parameter appears nonlinearly. *J. Comput. Phys.* 55.
- Chomaz, J.-M., Huerre, P. & Redekopp, L. G. 1991 A frequency selection criterion in spatially developing flows. *Stud. Appl. Math.* 84, 119–144.
- Grosch, C. E. & Orszag, S. A. 1977 Numerical solution of problems in unbounded regions: coordinate transforms. *J. Comput. Phys.* 25.
- Huerre, P. & Monkewitz, P. A. 1985 Absolute and convective instabilities in free shear layers. *J. Fluid Mech.* 159, 151–168.
- Huerre, P. & Monkewitz, P. A. 1990 Local and global instabilities in spatially developing flows. *Annu. Rev. Fluid Mech.* 22, 473–537.
- McKeon, B. J. & Sharma, A. S. 2010 A critical-layer framework for turbulent pipe flow. *J. Fluid Mech.* 658, 336–382.
- Michalke, A. 1964 On the inviscid instability of the hyperbolic-tangent velocity profile. *J. Fluid Mech.* 19, 543–556.
- Michalke, A. 1965 On spatially growing disturbances in an inviscid shear layer. *J. Fluid Mech.* 23, 521–544.
- Monkewitz, P. A. 1988 The absolute and convective nature of instability in two-dimensional wakes at low Reynolds numbers. *Phys. Fluids* 31, 999–1006.
- Orszag, S. A. 1971 Accurate solution of the Orr–Sommerfeld stability equation. *J. Fluid Mech.* 50, 689–703.
- Pier, B. 2002 On the frequency selection of finite-amplitude vortex shedding in the cylinder wake. *J. Fluid Mech.* 458, 407–417.
- Schmid, P. J. & Henningson, D. S. 2001 *Stability and Transition in Shear Flows*. Springer.
- Trefethen, L. N. 2000 *Spectral Methods in MATLAB*. SIAM.
- Trefethen, L. N., Trefethen, A. E., Reddy, S. C. & Driscoll, T. A. 1993 Hydrodynamic stability without eigenvalues. *Science* 261, 578–584.
- Yeh, C.-A. & Taira, K. 2019 Resolvent-analysis-based design of airfoil separation control. *J. Fluid Mech.* 867.
