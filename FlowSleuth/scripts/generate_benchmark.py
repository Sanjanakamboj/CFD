#!/usr/bin/env python3
"""Generate the fixed, synthetic-but-physically-grounded FlowSleuth benchmark."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "evaluation" / "benchmark"


CASES = [
    {
        "id": "case-01-courant",
        "title": "Transient run diverges after the first step",
        "context": "Incompressible external-aerodynamics startup from a uniform field.",
        "root_cause": "courant_instability",
        "files": {
            "system/controlDict": "application pimpleFoam;\nstartTime 0;\ndeltaT 0.02;\nadjustTimeStep no;\nmaxCo 1.0;\n",
            "solver.log": "Time = 0.02\nCourant Number mean: 0.81 max: 12.6\nsmoothSolver: Solving for Ux, Initial residual = 0.91\nFOAM FATAL ERROR: Floating point exception\n",
        },
        "evidence": [("solver.log", "Courant Number mean")],
        "actions": ["reduce_time_step", "enable_adjustable_time_step"],
    },
    {
        "id": "case-02-mesh",
        "title": "Pressure solution fails on a distorted mesh",
        "context": "A snappyHexMesh case was run before resolving all mesh-quality warnings.",
        "root_cause": "mesh_non_orthogonality",
        "files": {
            "mesh-check.log": "Mesh stats: 218400 cells\nMax non-orthogonality = 82.4 average = 21.7\nFailed 2 mesh checks\n",
            "solver.log": "Time = 14\nGAMG: Solving for p, Initial residual = 0.8, Final residual = 0.71, No Iterations 350\nSolution not converging\n",
        },
        "evidence": [("mesh-check.log", "Max non-orthogonality"), ("mesh-check.log", "Failed 2 mesh")],
        "actions": ["repair_mesh", "rerun_mesh_checks"],
    },
    {
        "id": "case-03-boundaries",
        "title": "Outlet backflow and continuity growth",
        "context": "A short diffuser places a fixed-value outlet too close to separated flow.",
        "root_cause": "boundary_condition_inconsistency",
        "files": {
            "0/p": "inlet { type zeroGradient; }\noutlet { type fixedValue; value uniform 0; }\n",
            "solver.log": "Time = 220\nCourant Number mean: 0.6 max: 6.4\nReverse flow detected on 38 percent of outlet faces\ntime step continuity errors : sum local = 0.24, global = 0.19, cumulative = 1.42e+02\n",
        },
        "evidence": [("solver.log", "Reverse flow detected"), ("solver.log", "continuity errors")],
        "actions": ["audit_boundary_conditions", "correct_pressure_velocity_pairing"],
    },
    {
        "id": "case-04-wall-treatment",
        "title": "Near-wall turbulence treatment is outside its valid range",
        "context": "A high-Reynolds-number airfoil mesh was reused with a low-Re wall treatment.",
        "root_cause": "turbulence_wall_treatment_mismatch",
        "files": {
            "0/nut": "airfoil { type nutWallFunction; value uniform 0; }\n",
            "post/yplus.log": "wall patch airfoil: y+ min 2.1 mean 311 max 840\n",
        },
        "evidence": [("0/nut", "nutWallFunction"), ("post/yplus.log", "y+ min")],
        "actions": ["match_wall_functions", "check_y_plus"],
    },
    {
        "id": "case-05-linear-solver",
        "title": "Velocity equation stalls despite a valid mesh",
        "context": "The case starts cleanly but the chosen linear-solver settings do not reduce residuals.",
        "root_cause": "linear_solver_stagnation",
        "files": {
            "mesh-check.log": "Mesh OK. Max non-orthogonality = 41.2\n",
            "system/fvSolution": "solvers\n{\n    U { solver smoothSolver; tolerance 1e-14; relTol 0; }\n}\n",
            "solver.log": "Time = 30\nResidual oscillation observed around 0.4\nU residual increased on the last correction\nsmoothSolver: Solving for Ux, Initial residual = 0.44, Final residual = 0.39, No Iterations 500\nSolver stagnated before reaching tolerance\n",
        },
        "evidence": [("system/fvSolution", "tolerance 1e-14"), ("solver.log", "Solver stagnated")],
        "actions": ["adjust_solver_tolerances", "change_preconditioner"],
    },
    {
        "id": "case-06-relaxation",
        "title": "Steady residuals oscillate after an aggressive control change",
        "context": "Relaxation factors were increased to accelerate an otherwise stable run.",
        "root_cause": "under_relaxation_instability",
        "files": {
            "system/fvSolution": "relaxationFactors\n{\n    fields { p 0.91; }\n    equations { U 0.95; }\n}\n",
            "solver.log": "Iteration 40: U residual increased from 2.0e-3 to 7.1e-2\nResidual oscillation persisted for 25 iterations\n",
        },
        "evidence": [("system/fvSolution", "U 0.95"), ("solver.log", "Residual oscillation")],
        "actions": ["lower_relaxation_factors", "monitor_residual_trends"],
    },
    {
        "id": "case-07-thermo",
        "title": "Compressible case reaches a non-physical temperature",
        "context": "A heated nozzle calculation fails during a sharp startup transient.",
        "root_cause": "invalid_thermophysical_state",
        "files": {
            "constant/thermophysicalProperties": "mixture { molWeight 28.9; Cp 1005; }\n",
            "solver.log": "Time = 0.0008\nCourant Number mean: 0.7 max: 7.9\nFOAM FATAL ERROR: negative temperature Tmin = -45.2 supplied to equation of state\n",
        },
        "evidence": [("solver.log", "negative temperature")],
        "actions": ["validate_material_properties", "bound_temperature_pressure"],
    },
    {
        "id": "case-08-unsteady",
        "title": "Steady solver cannot settle a bluff-body wake",
        "context": "The mean drag is needed, but the physical wake contains periodic shedding.",
        "root_cause": "steady_transient_mismatch",
        "files": {
            "system/controlDict": "application simpleFoam;\nendTime 5000;\n",
            "post/forces.log": "Periodic lift coefficient observed; Strouhal estimate = 0.19\nVortex shedding remains phase coherent\n",
        },
        "evidence": [("system/controlDict", "application simpleFoam"), ("post/forces.log", "Periodic lift")],
        "actions": ["switch_to_transient_solver", "estimate_physical_time_scale"],
    },
    {
        "id": "case-09-initialization",
        "title": "Initial velocity field has incompatible dimensions",
        "context": "A field copied from another case was edited manually before startup.",
        "root_cause": "initialization_inconsistency",
        "files": {
            "0/U": "dimensions [0 2 -1 0 0 0 0];\ninternalField uniform (25 0 0);\n",
            "solver.log": "FOAM FATAL IO ERROR: inconsistent dimensions for operation U + UInf\ndimension mismatch in field 0/U\n",
        },
        "evidence": [("solver.log", "inconsistent dimensions"), ("solver.log", "dimension mismatch")],
        "actions": ["reinitialize_fields", "validate_dimensions"],
    },
    {
        "id": "case-10-mass-balance",
        "title": "Persistent global mass imbalance",
        "context": "A ventilation-domain run converges locally but violates global conservation.",
        "root_cause": "mass_imbalance",
        "files": {
            "post/fluxes.log": "inlet mass flow = 1.00 kg/s\noutlet mass flow = 0.71 kg/s\n",
            "solver.log": "time step continuity errors : sum local = 0.004, global = 0.29, cumulative = 3.10e+01\nResidual targets reached but conservation check failed\n",
        },
        "evidence": [("solver.log", "continuity errors")],
        "actions": ["check_mass_balance", "audit_open_boundaries"],
    },
    {
        "id": "case-11-pressure-reference",
        "title": "Closed incompressible domain has a singular pressure system",
        "context": "All boundaries use zero-gradient pressure and no reference cell is configured.",
        "root_cause": "reference_pressure_missing",
        "files": {
            "system/fvSolution": "PIMPLE { nOuterCorrectors 2; }\n",
            "solver.log": "GAMG warning: pressure matrix singular; cannot set reference level\nFOAM FATAL ERROR: cannot set reference for field p\n",
        },
        "evidence": [("solver.log", "pressure matrix singular"), ("solver.log", "cannot set reference for field")],
        "actions": ["set_pressure_reference", "check_closed_domain_constraints"],
    },
    {
        "id": "case-12-cascade",
        "title": "Unbounded convection triggers an overshoot and then a Courant cascade",
        "context": "A high-speed startup uses an unbounded velocity convection scheme. High Courant numbers are downstream symptoms, not the initiating defect.",
        "root_cause": "numerical_scheme_overshoot",
        "files": {
            "solver.log": "Time = 0.001\nCourant Number mean: 0.7 max: 9.8\nTime = 0.002\nCourant Number mean: 1.4 max: 18.2\nboundedness check failed: velocity overshoot; max(U) = 2.4e+04\nFOAM FATAL ERROR: Floating point exception\n",
            "system/fvSchemes": "divSchemes\n{\n    div(phi,U) Gauss linear;\n}\n",
        },
        "evidence": [("system/fvSchemes", "div(phi,U)"), ("solver.log", "velocity overshoot")],
        "actions": ["use_bounded_scheme", "inspect_gradient_quality"],
    },
]


def evidence_id(files: dict[str, str], filename: str, needle: str) -> str:
    for index, line in enumerate(files[filename].splitlines(), start=1):
        if needle in line:
            return f"{filename}:L{index}"
    raise ValueError(f"Evidence selector not found: {filename!r} / {needle!r}")


def main() -> None:
    cases_dir = BENCHMARK / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    ground_truth: list[dict[str, object]] = []
    for case in CASES:
        case_dir = cases_dir / case["id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "case_id": case["id"],
            "title": case["title"],
            "context": case["context"],
            "provenance": "Synthetic case created for the FlowSleuth benchmark; contains no private data.",
        }
        (case_dir / "case.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        for relative, content in case["files"].items():
            path = case_dir / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        ground_truth.append(
            {
                "case_id": case["id"],
                "root_cause": case["root_cause"],
                "required_evidence": [
                    evidence_id(case["files"], filename, needle)
                    for filename, needle in case["evidence"]
                ],
                "required_actions": case["actions"],
            }
        )
    (BENCHMARK / "ground_truth.json").write_text(
        json.dumps(ground_truth, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Generated {len(CASES)} cases in {BENCHMARK}")


if __name__ == "__main__":
    main()
