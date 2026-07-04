# Extensions — Future Work

Once the base project (Modules 1-4) is validated, these research-style
extensions build on the same mesh/case infrastructure. None are built yet —
this is a scoped backlog, each with what it would take to add.

## Rotating cylinder — Magnus effect

Spin the cylinder at a non-dimensional rate `alpha = omega*D/(2*U_inf)`. In
OpenFOAM: change the cylinder wall BC from `noSlip` to `movingWallVelocity`
(or a rotating `MRF`/`solidBodyMotionFunction` if spinning the mesh itself).
Expect a lift force to develop even without shedding (Magnus effect), growing
with `alpha` up to the point vortex shedding is suppressed entirely at high
spin rates. Validation target: lift coefficient vs `alpha` curves are
well-documented in the literature for `Re` in the few-hundred range.

## Oscillating cylinder — fluid-structure interaction (FSI)

Prescribe (or, more ambitiously, dynamically couple) a cross-flow oscillation
`y(t) = A sin(2*pi*f_e*t)` and sweep the excitation frequency `f_e` near the
natural shedding frequency `f_shed = St*U_inf/D`. Expect **lock-in**: over a
frequency range around `f_e ~= f_shed`, the shedding frequency locks to the
cylinder's motion rather than its natural value. Needs a dynamic mesh
(`pimpleFoam` + `dynamicMeshDict`, e.g. `solidBodyMotionFunction` for
prescribed motion, or a proper 1-DOF spring-mass coupling for a real FSI
solve). This is the natural next step after the base Re sweep, since it
reuses the same mesh and the Re=100-200 solvers almost directly.

## Tandem cylinders — wake interference

Two cylinders in-line, spacing `L/D` swept from ~1.5 (single-bluff-body
regime) through ~3.5-4 (critical spacing, bistable wake) to >5 (independent
shedding, two distinct Strouhal peaks). Needs a new mesh (two circular holes
instead of one) — straightforward extension of `mesh_builder.py` (parametrize
number/spacing of cylinders) but the wake-refinement box needs to cover both
bodies and the interaction region between them.

## Square cylinder — comparison with circular

Same Re range, replace the circular cylinder with a square (fixed separation
points at the corners, unlike a circular cylinder where the separation point
depends on Re). Expect a noticeably different (higher, less Re-sensitive)
Strouhal number (~0.12-0.15) and higher drag coefficient. Good contrast case
for the validation notebook — demonstrates the separation-point physics from
`01_cfd_fundamentals/01_physics_and_theory.ipynb` directly (fixed vs
Re-dependent separation).

## Turbulence model comparison (beyond Re=1000's k-omega SST)

Re-run Re=1000 (and optionally higher Re) with additional RANS models
(realizable k-epsilon, Spalart-Allmaras) and, as a stretch goal, an LES run
(e.g. `pimpleFoam` with a Smagorinsky or WALE subgrid model) to see how much
the 2D URANS approximation (flagged as a caveat throughout this project)
diverges from a model that can at least partially resolve unsteady turbulent
structures. A true LES comparison would need a 3D mesh (spanwise extent with
periodic boundaries, not the single-cell-thick pseudo-2D mesh used
throughout this project) — the biggest infrastructure lift on this list.
