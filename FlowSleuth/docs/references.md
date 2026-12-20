# Technical references

FlowSleuth's benchmark is synthetic, but its signals and bounded remediation vocabulary are based on documented OpenFOAM concepts. These references support the engineering plausibility of the cases; they are not used as hidden labels or inputs to the scorer.

| Benchmark concept | Primary reference | How it is used |
|---|---|---|
| Courant-number instability | [OpenFOAM `CourantNo`](https://doc.openfoam.com/2212/tools/post-processing/function-objects/field/CourantNo/) | Supports treating the Courant number as a time-step and flux-dependent limit on numerical performance. |
| Pressure-velocity controls and pressure reference | [OpenFOAM `fvSolution`](https://doc.openfoam.com/2306/fundamentals/case-structure/fvsolution/) | Documents solver controls including non-orthogonal correction and `pRefCell`/`pRefValue`. |
| Continuity error | [OpenFOAM `continuityError`](https://doc.openfoam.com/2312/tools/post-processing/function-objects/field/continuityError/) | Supports distinguishing local, global, and cumulative flux-conservation error signals. |
| Bounded convection schemes | [OpenFOAM divergence schemes](https://doc.openfoam.com/2606/tools/processing/numerics/schemes/divergence/) | Documents bounded and limited divergence schemes and their role as convergence aids. |
| Wall treatment and y-plus | [OpenFOAM wall functions](https://doc.openfoam.com/2606/tools/processing/models/turbulence/ras/wall-functions/) and [`yPlus`](https://doc.openfoam.com/2212/tools/post-processing/function-objects/field/yPlus/) | Grounds the wall-treatment mismatch case and its evidence vocabulary. |
| Residual-based termination | [OpenFOAM case termination](https://doc.openfoam.com/2306/tools/processing/numerics/solvers/case-termination/) | Supports the distinction between solver convergence controls and physical validity. |

## Scope boundary

These sources establish that the cited quantities and controls are meaningful OpenFOAM concepts. They do not prove that a single remediation is universally correct. FlowSleuth therefore returns a bounded investigation plan, never edits a case, never launches a solver, and requires a qualified engineer to approve changes.
