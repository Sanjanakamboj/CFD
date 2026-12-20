# Turbulence-modelling fidelity at Re = 3900: 2D URANS vs. coarse 3D LES for flow past a circular cylinder

Flow past a circular cylinder at Re = U∞D/ν = 3900 is the classic benchmark for large-eddy
simulation (LES). Here the same cross-section mesh is used for two of my own OpenFOAM runs:

1. a **2D URANS** run with the k-ω SST model;
2. a **coarse 3D LES** (WALE sub-grid model, spanwise extent πD, 1.26 M cells).

Both are compared with **published DNS, LES and experimental data** (Lehmkuhl et al. 2013;
Ma et al. 2000; Dong et al. 2006; Parnaudeau et al. 2008; Kravchenko & Moin 2000; Breuer 1998;
Norberg; Lourenco & Shih). The reference values are other authors' published results; they are
not computed here. All numbers in the "2D URANS" and "Coarse 3D LES" columns come from the
output files of the runs in this repository.

## Summary

| | 2D URANS (k-ω SST) | Coarse 3D LES (WALE) | DNS, Lehmkuhl et al. 2013 |
|---|---|---|---|
| Strouhal number St | 0.248 (+15 %) | 0.203 (−6 %) | 0.215 |
| Mean drag coefficient C_D | 1.568 (+54 %) | 1.149 (+13 %) | 1.015 |
| Recirculation length L_r/D | 0.28 (−80 %) | 1.05 (−23 %) | 1.36 |
| Base suction −C_pb | 1.95 (+109 %) | 1.12 (+20 %) | 0.935 |

- **2D URANS** misses the wake badly: the shed vortices stay strictly two-dimensional and
  periodic, the recirculation bubble is a fifth of the DNS length and the drag is 54 % too
  high. The separation angle (+10 %) and Strouhal number (+15 %) are the least affected.
- **Coarse LES** gets the shedding frequency (−6 %), the mean separation angle (88°, same as
  the DNS) and the peak Reynolds stresses (+3 % to +10 %) close to the DNS. Its recirculation
  bubble is too short (shorter than every published value), and its drag and base suction
  are too high.
- The LES statistics cover 21 shedding periods, against 858 in the reference DNS. The
  [limitations](#limitations) section lists what was not tested.

## Contents

- [Summary](#summary)
- [Set-up](#set-up)
- [Results](#results)
- [Laminar context (Re = 100 and 200)](#laminar-context-re--100-and-200)
- [Limitations](#limitations)
- [Reproducing](#reproducing)
- [References](#references)

## Set-up

Non-dimensional: D = 1, U∞ = 1, ν = 1/3900. OpenFOAM v2512 (`opencfd/openfoam-default` Docker
image, arm64), solver `pimpleFoam` (PISO mode: 1 outer corrector, 2 pressure correctors).

### Domain and boundary conditions

| | |
|---|---|
| Domain | x ∈ [−10D, 20D], y ∈ [−10D, 10D] (blockage 5 %); cylinder centre at the origin |
| Span | LES: Lz = πD, periodic (cyclic) front/back. URANS: one cell in z, `empty` front/back |
| Inlet | U = (1, 0, 0), ∂p/∂n = 0; URANS: k = 1.5 × 10⁻⁴ (Tu = 1 %), ν_t/ν = 1 |
| Outlet | p = 0, `inletOutlet` velocity |
| Top/bottom | slip |
| Cylinder | no-slip; URANS wall-resolved (k = 10⁻¹², `omegaWallFunction`, `nutLowReWallFunction`) |

### Mesh (`case/make_case.py`, blockMesh, all-hexahedral)

![mesh](figures/mesh.png)

| | |
|---|---|
| Topology | 12 blocks: O-grid annulus r = 0.5D → 2D (4 blocks) + 8 H-blocks |
| Cells per x-y plane | 26 194 |
| Around the cylinder | 192 cells (Δs = 0.016D at the wall) |
| Wall-normal | first cell 0.002D, 54 radial cells in the annulus |
| Near wake (x/D ≈ 1–3) | Δx ≈ Δy ≈ 0.03–0.07D |
| LES span | 48 cells, Δz = 0.065D |
| Total cells | URANS 26 194; LES 1 257 312 |
| Quality (`checkMesh`) | max non-orthogonality 44° (mean 9°), max skewness 0.41, max aspect ratio 32 (LES) |

Wall resolution at the last time step: y⁺ of the first cell ≤ 0.87 (mean 0.45) for the URANS
and ≤ 0.83 (mean 0.42) for the LES. The LES does not use a wall model.

### Numerics

| | 2D URANS | Coarse 3D LES |
|---|---|---|
| Model | k-ω SST (`kOmegaSST`) | WALE, Δ = (cell volume)^(1/3) |
| Convection of U | `linearUpwind` (2nd order upwind-biased) | `LUST` (75 % central / 25 % linear-upwind) |
| Time | 2nd-order backward, adaptive Δt, target max Courant 0.9 | 2nd-order backward, adaptive Δt, target max Courant 0.8 |
| Initial condition | uniform flow | URANS solution at t = 77.9 mapped onto the 3D mesh, plus 3D random noise (amplitude 0.1 U∞, `scripts/add_noise.py`) |
| Averaging window | t = 100–217.9 (28 shedding periods; t < 100 discarded) | t = 40–150 (21 shedding periods; t < 40 discarded) |

Statistics: `fieldAverage` (mean and Reynolds stresses), forces every time step, base pressure
from a probe at the rear stagnation point, reference pressure from the area-averaged inlet
pressure. LES statistics are also averaged over the span. Recirculation length L_r is measured
from the cylinder base (x = 0.5D) to the end of the reverse-flow region on y = 0.

### Run times and hardware

| | 2D URANS | Coarse 3D LES |
|---|---|---|
| Machine | MacBook Pro (Apple M5 Pro), Docker Desktop VM, 1 core | same laptop, separate colima VM (6 vCPUs, 8 GB), 6 MPI ranks |
| Simulated time | t = 0–220 D/U∞ | t = 0–150 D/U∞ |
| Time steps | 27 988 (max Courant 0.94) | 20 164, mean Δt = 0.0074 D/U∞ (max Courant 0.84) |
| Wall-clock time | 83 min (two segments, 12 + 71 min) | 7.5 h (≈ 45 core-hours) |

The laptop was shared with other jobs throughout, so these times are only indicative. The
URANS was stopped once at t = 77.9 (Docker restart) and continued from that save. A first LES
attempt on Docker Desktop's 8 shared vCPUs ran at 60–80 s per time step because of CPU
contention; it was stopped and restarted from the same initial condition in a separate VM.
The LES was planned to t = 250 and shortened to t = 150 for the same reason.

## Results

### Integral quantities and wake statistics

Δ is relative to the primary reference, the DNS of Lehmkuhl et al. (2013) (span πD, 858
shedding cycles). C_pb and U_min are negative and are compared as magnitudes. All reference
values are other authors' published results; where each one was read is listed in
[`references/README.md`](references/README.md). Full numbers: `results/summary.json`.

| Metric | 2D URANS (k-ω SST) | Coarse 3D LES (WALE) | Primary reference | Δ 2D URANS | Δ Coarse 3D LES | Other references |
|---|---|---|---|---|---|---|
| Strouhal number St | 0.248 | 0.203 | 0.215 (Lehmkuhl 2013 DNS) | +15 % | −6 % | 0.219 (Ma 2000 DNS, Lz=πD); 0.203 (Ma 2000 DNS, Lz=2πD); 0.208 (Parnaudeau 2008 PIV/HWA); 0.210 (Kravchenko & Moin 2000 LES); 0.215 (Breuer 1998 LES) |
| Mean drag coefficient C_D | 1.568 | 1.149 | 1.015 (Lehmkuhl 2013 DNS) | +54 % | +13 % | 0.840 (Ma 2000 DNS, Lz=πD); 0.960 (Ma 2000 DNS, Lz=2πD); 1.040 (Kravchenko & Moin 2000 LES); 1.016 (Breuer 1998 LES); 0.980 (Norberg exp. (Re=4020)); 0.980 (Lourenco & Shih exp.) |
| RMS lift coefficient C_L' | 1.076 | 0.330 | — | n/a | n/a | — |
| Base suction −C_pb | 1.951 | 1.121 | 0.935 (Lehmkuhl 2013 DNS) | +109 % | +20 % | 0.880 (Ma 2000 DNS, Lz=πD); 0.880 (Dong 2006 DNS); 0.940 (Kravchenko & Moin 2000 LES); 0.941 (Breuer 1998 LES); 0.880 (Norberg exp. (Re=4020)); 0.900 (Lourenco & Shih exp.) |
| Recirculation length L_r/D | 0.28 | 1.05 | 1.36 (Lehmkuhl 2013 DNS) | −80 % | −23 % | 1.59 (Ma 2000 DNS, Lz=πD); 1.12 (Ma 2000 DNS, Lz=2πD); 1.36 (Dong 2006 DNS); 1.51 (Parnaudeau 2008 PIV/HWA); 1.35 (Kravchenko & Moin 2000 LES); 1.37 (Breuer 1998 LES) |
| Peak mean reverse flow −U_min/U∞ (centreline) | 0.042 | 0.300 | 0.261 (Lehmkuhl 2013 DNS) | −84 % | +15 % | 0.291 (Dong 2006 DNS) |
| Mean separation angle θ_sep (deg) | 97.0 | 88.0 | 88.0 (Lehmkuhl 2013 DNS) | +10 % | 0 % | 88.0 (Kravchenko & Moin 2000 LES); 87.4 (Breuer 1998 LES); 85.0 (Lourenco & Shih exp.) |

Peak Reynolds stresses in the near wake (searched over 0.5 < x/D < 4, |y/D| < 1.5; for the
URANS the modelled part 2k/3 is added to the normal stresses):

| Quantity | 2D URANS (k-ω SST) (x/D, y/D) | Coarse 3D LES (WALE) (x/D, y/D) | Lehmkuhl 2013 DNS (x/D, y/D) | Δ 2D URANS | Δ Coarse 3D LES |
|---|---|---|---|---|---|
| max <u'u'>/U∞² | 0.617 (0.82, -0.36) | 0.243 (1.27, +0.41) | 0.237 (1.58, +0.31) | +160 % | +3 % |
| max <v'v'>/U∞² | 1.239 (1.07, -0.02) | 0.495 (1.62, -0.03) | 0.468 (2.00, +0.00) | +165 % | +6 % |
| −min <u'v'>/U∞² (y > 0) | 0.236 (1.08, +0.27) | 0.137 (1.58, +0.34) | 0.125 (1.94, +0.39) | +89 % | +10 % |

St is from the peak of the lift spectrum; counting zero up-crossings of C_L gives 0.248 (URANS)
and 0.205 (LES).

### Figures

![force history](figures/force_history.png)

*Drag and lift coefficients; the shaded part is the averaging window.*

![lift spectrum](figures/lift_spectrum.png)

*Normalised power spectral density of C_L.*

![centreline velocity](figures/centreline_velocity.png)

*Mean streamwise velocity on the wake centreline (x measured from the cylinder centre).
Circles: Parnaudeau et al. (2008) PIV, digitised by Zhang et al. (2026).*

![mean velocity profiles](figures/profiles_mean_velocity.png)

*Mean velocity profiles at x/D = 1.06, 1.54 and 2.02; circles at x/D = 1.06: Parnaudeau et al.
(2008) PIV, digitised by Zhang et al. (2026).*

![Reynolds stress profiles](figures/profiles_reynolds_stress.png)

*Reynolds-stress profiles at the same stations (resolved stresses for the LES; resolved plus
2k/3 on the normal stresses for the URANS).*

![pressure coefficient](figures/pressure_coefficient.png)

*Mean pressure coefficient on the cylinder surface; the bar at 178° is the range of the
published base-pressure values.*

### Discussion

**2D URANS.** The k-ω SST model is active in the wake (time-averaged ν_t/ν of about 9 in the
near wake and about 23 further downstream), yet the run settles into perfectly periodic
shedding with C_L' ≈ 1.08. A 2D simulation cannot break the shed vortices up along the span,
so they roll up too close to the cylinder: the bubble is 0.28D long instead of 1.36D, the base
suction is about twice the DNS value and the Reynolds-stress peaks are 1.9–2.6 times too large
and sit too close to the cylinder. The separation angle (+10 %) and the Strouhal number (+15 %) are the least affected
quantities.

**Coarse 3D LES.** The run is three-dimensional and irregular: the shedding period varies by
about ±5 % from cycle to cycle, and C_D and C_L show a slower modulation (for example the
higher-drag episode around t ≈ 75–100). What agrees with the DNS:

- St = 0.203–0.205, inside the published range 0.203–0.219;
- θ_sep = 88.0°, equal to the DNS value;
- peak ⟨u'u'⟩, ⟨v'v'⟩ and ⟨u'v'⟩ within +3 %, +6 % and +10 % of the DNS.

What does not:

- L_r/D = 1.05 is shorter than every published value in the table (1.12–1.59), and shorter
  than the short-bubble state ("mode H", L_r/D ≈ 1.26) that Lehmkuhl et al. (2013) identify
  in their DNS;
- consistently with the short bubble, the strongest reverse flow (−0.30) and the stress peaks
  sit closer to the cylinder than in the DNS (⟨v'v'⟩ peak at x/D = 1.62 instead of 2.00), the
  base suction is 20 % too high and C_D is 13 % too high;
- at x/D = 1.06 the mean ⟨U⟩ profile is V-shaped with ⟨U⟩ = −0.30 on the centreline, while
  the PIV of Parnaudeau et al. (2008) is U-shaped with about −0.12 there.

The time- and span-averaged sub-grid viscosity is about half the molecular viscosity in the
near wake (ν_sgs/ν ≈ 0.5, at most 1.25), far below the URANS eddy viscosity (ν_t/ν ≈ 9–23). The
probable cause of the short bubble is the coarse resolution of the separating shear layers
(and the 25 % upwind part of the LUST scheme), which can make them transition too early. This
was **not** tested: no finer mesh, longer span or different scheme was run.

**Statistical uncertainty of the LES.** Splitting the window in two halves gives C_D =
1.17 / 1.13, C_L' = 0.38 / 0.29 and St = 0.204 / 0.206 (spectral). The mean drag and the
Strouhal number are therefore known to within a few per cent; C_L' is uncertain by about
±15 %. Lehmkuhl et al. (2013) report that the near wake switches between a short and a long
recirculation state on time scales of many shedding cycles, so 21 periods cannot be expected
to converge L_r.

## Laminar context (Re = 100 and 200)

For context only, the same force analysis (`scripts/laminar_context.py`) was applied to my
earlier 2D laminar `icoFoam` runs at Re = 100 and 200 from the
[`Flow past cylinder`](https://github.com/Sanjanakamboj/CFD/tree/main/Flow%20past%20cylinder)
folder of my CFD repository (their own mesh and set-up, described there). These are laminar
simulations with no turbulence model; they are **not** turbulence simulations and not DNS of
turbulence, and they are not part of the Re = 3900 comparison.

| Case | Window (shedding periods) | St (up-crossing / spectral) | Mean C_D | C_L' |
|---|---|---|---|---|
| Re = 100, 2D laminar | t = 60–80 (3) | 0.169 / 0.173 | 1.387 | 0.226 |
| Re = 200, 2D laminar | t = 40–80 (7) | 0.198 / 0.192 | 1.379 | 0.488 |

The windows are short (those runs end at t = 80), so these values carry a larger statistical
uncertainty than the Re = 3900 results, and they have not been compared with references here.

## Limitations

- **One coarse LES mesh.** 1.26 M cells, Δz = 0.065D, one resolution; no grid-, span- or
  scheme-sensitivity study. The LUST convection scheme adds some numerical dissipation.
- **Short averaging.** 21 shedding periods (planned: about 40) against 858 in the reference
  DNS; L_r/D and C_L' in particular are not converged (see the half-window check above).
- **Spanwise extent πD** with periodic sides, as in several references. The two Ma et al.
  (2000) DNS in the table, with spans of 2πD and πD, give L_r/D = 1.12 and 1.59.
- **Domain and inflow.** Domain 30D × 20D (5 % blockage) with slip side walls; uniform,
  disturbance-free inflow for the LES; Tu = 1 % and ν_t/ν = 1 at the URANS inlet. None of
  these was varied.
- **URANS.** One model (k-ω SST), 2D only. 3D URANS or hybrid RANS-LES models were not tried.
- **Initial condition.** The LES starts from the mapped URANS field plus random 3D noise;
  t = 0–40 is discarded before averaging.
- **Reference data.** Most reference values come from the tables of Lehmkuhl et al. (2013)
  and were not re-read in the original papers. The Parnaudeau et al. curves are third-party
  digitisations (reading uncertainty 1–2 % of the axis range). No verified reference value of
  C_L' was found.
- **Mesh.** Maximum non-orthogonality 44°. The small kinks in the ⟨V⟩ profiles at
  y ≈ ±1.41D (both runs) sit on the block edges where the O-grid meets the H-blocks.
- **Pressure reference.** C_p uses the mean inlet pressure as reference (front stagnation
  C_p = 1.002 in the LES).
- **Not done.** Spectral POD of the LES wake was planned as an option and dropped for time.
- **Run times** were measured on a shared laptop and are only indicative.

## Reproducing

```bash
python3 -m pytest tests -q          # unit tests (no OpenFOAM needed)
./reproduce.sh                      # full study: meshes, both runs, analysis, figures
```

`reproduce.sh` uses Docker with `opencfd/openfoam-default` (OpenFOAM v2512) and Python 3 with
numpy, scipy and matplotlib. The LES reported above was mapped from the URANS field at
t = 77.9; `reproduce.sh` maps it from the final URANS field, so a rerun gives a different
instantaneous history and statistically comparable, not identical, results. Set `LES_CTX=<docker context>` to run the LES in another Docker VM
and `CFD_REPO=<path>` (a clone of github.com/Sanjanakamboj/CFD) to add the laminar context.

| Path | Content |
|---|---|
| `case/make_case.py` | parametric mesh (blockMeshDict) and case generator |
| `scripts/prepare_les.sh`, `scripts/add_noise.py` | map the URANS field onto the 3D mesh and add 3D noise |
| `scripts/analyse_forces.py` | mean C_D, RMS C_L, Strouhal number (Welch spectrum and zero up-crossings), base pressure |
| `scripts/analyse_fields.py` | span-averaged mean flow: centreline, L_r, profiles, C_p(θ), separation angle, peak stresses |
| `scripts/compare.py` | comparison table and figures |
| `scripts/foamio.py` | small reader for OpenFOAM ASCII/binary fields |
| `references/` | published reference values and digitised curves, with sources and licences |
| `results/` | analysis output (JSON/NPZ) and `comparison_table.md` |

## References

Full citations, the exact table/page each number was taken from, and licences of the digitised
curves are in [`references/README.md`](references/README.md).
