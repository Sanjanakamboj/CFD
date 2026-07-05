"""Extract lift/drag coefficients from an OpenFOAM airfoil case: the
converged (tail-averaged) Cl/Cd from the forceCoeffs postProcessing output,
plus the pressure/viscous breakdown that only appears in the solver's own
console log (the coefficient.dat file only has a front/rear geometric split,
not a pressure/viscous mechanism split -- see cfd_common/foam_postprocess.py).
"""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "cfd_common"))
from foam_postprocess import force_coeff_tail_stats, parse_residuals, is_converged

BREAKDOWN_RE = re.compile(
    r"^\s*(Cd|Cl):\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)"
)


def load_pressure_viscous_breakdown(log_path):
    """Parses the LAST 'forceCoeffs ... write:' block in the solver log for
    the Total/Pressure/Viscous/Internal breakdown of Cd and Cl.
    """
    breakdown = {}
    with open(log_path) as f:
        for line in f:
            m = BREAKDOWN_RE.match(line)
            if m:
                coeff, total, pressure, viscous, internal = m.groups()
                breakdown[coeff] = dict(
                    total=float(total), pressure=float(pressure),
                    viscous=float(viscous), internal=float(internal),
                )
    return breakdown


def summarize_case(case_dir, solver="simpleFoam", tail_fraction=0.1):
    log_path = f"{case_dir}/log.{solver}"
    coeff_path = f"{case_dir}/postProcessing/forceCoeffs1/0/coefficient.dat"

    residuals = parse_residuals(log_path)
    stats = force_coeff_tail_stats(coeff_path, tail_fraction)
    breakdown = load_pressure_viscous_breakdown(log_path)

    return dict(
        Cd_mean=stats["Cd_mean"], Cd_std=stats["Cd_std"],
        Cl_mean=stats["Cl_mean"], Cl_std=stats["Cl_std"],
        Cd_breakdown=breakdown.get("Cd"), Cl_breakdown=breakdown.get("Cl"),
        converged=is_converged(residuals, tol=1e-5, fields=("p", "Ux", "Uy")),
        n_iterations=len(next(iter(residuals.values()), [])),
    )


def print_summary(case_dir, solver="simpleFoam"):
    s = summarize_case(case_dir, solver)
    print(f"Iterations: {s['n_iterations']}  Converged: {s['converged']}")
    print(f"Cd = {s['Cd_mean']:.5f} +/- {s['Cd_std']:.2e}")
    print(f"Cl = {s['Cl_mean']:.5f} +/- {s['Cl_std']:.2e}")
    if s["Cd_breakdown"]:
        b = s["Cd_breakdown"]
        print(f"  Cd breakdown: pressure={b['pressure']:.5f}  viscous={b['viscous']:.5f}")
    if s["Cl_breakdown"]:
        b = s["Cl_breakdown"]
        print(f"  Cl breakdown: pressure={b['pressure']:.5f}  viscous={b['viscous']:.5f}")
