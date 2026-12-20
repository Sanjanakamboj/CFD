# FlowSleuth diagnostic report

## Finding: An unbounded convection scheme creates non-physical field overshoots

The available evidence most strongly supports this as the initiating cause. The workflow separately down-ranked downstream symptoms.

**Confidence:** 95%

## Evidence

- `system/fvSchemes:L3` - div(phi,U) Gauss linear;
- `solver.log:L5` - boundedness check failed: velocity overshoot; max(U) = 2.4e+04

## Recommended bounded actions

1. `use_bounded_scheme`
2. `inspect_gradient_quality`

**Alternatives considered:** `invalid_thermophysical_state`, `boundary_condition_inconsistency`

## Human checkpoint

No files were changed and no solver was rerun. A qualified CFD engineer must review the evidence and approve any remediation before it is applied.
