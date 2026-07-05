"""Compare OpenFOAM NACA0012 case results against the existing XFOIL polar
from the sibling Airfoil Design & Analysis project.

Note: the XFOIL binary itself is not available in this environment
(confirmed: airfoil_get_cp_distribution MCP tool errors with "XFoil binary
not found"), so this compares against the polar data already computed there
rather than invoking XFOIL fresh. If XFOIL becomes available, re-running
airfoil_get_cp_distribution at the exact matching alpha/Re would let a
point-by-point Cp comparison be added below.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "postprocessing"))
from cl_cd import summarize_case
from cp import compute_cp, split_upper_lower

import numpy as np

XFOIL_POLAR_PATH = (
    "/Users/sanju/Projects/Aerodynamics/Airfoil Design & Analysis/"
    "Airfoils/NACA 0012/polar_Re1000000.dat"
)


def load_xfoil_polar(path=XFOIL_POLAR_PATH):
    data = np.loadtxt(path, skiprows=1)
    return dict(alpha=data[:, 0], CL=data[:, 1], CD=data[:, 2], CDp=data[:, 3], CM=data[:, 4])


def xfoil_at_alpha(polar, alpha_deg):
    idx = np.argmin(np.abs(polar["alpha"] - alpha_deg))
    if abs(polar["alpha"][idx] - alpha_deg) > 1e-6:
        raise ValueError(f"alpha={alpha_deg} not found exactly in XFOIL polar (nearest: {polar['alpha'][idx]})")
    return dict(CL=polar["CL"][idx], CD=polar["CD"][idx], CDp=polar["CDp"][idx], CM=polar["CM"][idx])


def compare(case_dir, alpha_deg, solver="simpleFoam"):
    of = summarize_case(case_dir, solver)
    polar = load_xfoil_polar()
    xf = xfoil_at_alpha(polar, alpha_deg)

    print(f"=== NACA0012, Re=1e6, alpha={alpha_deg} deg ===")
    print(f"{'Quantity':<10}{'OpenFOAM':>12}{'XFOIL':>12}{'% diff':>10}")
    for key, of_val, xf_val in [
        ("Cl", of["Cl_mean"], xf["CL"]),
        ("Cd", of["Cd_mean"], xf["CD"]),
    ]:
        pct = 100 * (of_val - xf_val) / xf_val
        print(f"{key:<10}{of_val:>12.5f}{xf_val:>12.5f}{pct:>9.1f}%")

    print()
    print("Pressure/viscous breakdown (OpenFOAM only -- XFOIL reports CDp "
          f"(pressure/profile) = {xf['CDp']:.5f}, friction = {xf['CD']-xf['CDp']:.5f}):")
    if of["Cd_breakdown"]:
        b = of["Cd_breakdown"]
        print(f"  Cd: pressure={b['pressure']:.5f}  viscous={b['viscous']:.5f}")
    if of["Cl_breakdown"]:
        b = of["Cl_breakdown"]
        print(f"  Cl: pressure={b['pressure']:.5f}  viscous={b['viscous']:.5f}")

    print()
    print(f"Converged: {of['converged']} (n_iterations={of['n_iterations']})")
    print()
    print("KNOWN OPEN ISSUE: Cl is currently ~45-50% below XFOIL and pressure")
    print("drag ~10x XFOIL's CDp, despite y+ matching target (avg 0.57) and")
    print("two independent mesh refinements (leading-edge curvature, trailing-")
    print("edge gap resolution) leaving the result essentially unchanged --")
    print("root cause not yet identified (domain/BC treatment and a possible")
    print("real separation are the leading suspects, not mesh resolution).")

    return dict(openfoam=of, xfoil=xf)


def plot_cp_only(case_dir, save_path=None):
    """XFOIL Cp isn't available (no XFOIL binary here) -- just plots our own
    Cp distribution for visual inspection until a like-for-like comparison
    is possible.
    """
    cp_data = compute_cp(case_dir, export=True)
    from cp import plot_cp
    return plot_cp(cp_data, title="NACA0012 Cp (OpenFOAM only -- no XFOIL Cp available)",
                   save_path=save_path)


if __name__ == "__main__":
    compare("../cases/NACA0012_Re1e6_AoA4", alpha_deg=4.0)
    plot_cp_only("../cases/NACA0012_Re1e6_AoA4", save_path="cp_comparison.png")
