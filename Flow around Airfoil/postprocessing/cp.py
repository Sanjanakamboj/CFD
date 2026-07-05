"""Extract the surface pressure coefficient Cp(x/c) from an OpenFOAM airfoil
case, via foamToVTK (run in the container) + pyvista (read locally).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "solver"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "cfd_common"))
from docker_runner import run_in_container, print_result

import numpy as np


def export_airfoil_surface_vtk(case_dir, time="latestTime"):
    """Runs foamToVTK on just the 'airfoil' patch, writing a .vtp surface
    file with p/U/wallShearStress etc. Returns the path to that file."""
    script = f"""
foamToVTK -{time} -patches '(airfoil)' > log.foamToVTK 2>&1
tail -20 log.foamToVTK
"""
    result = run_in_container(os.path.abspath(case_dir), script, timeout=120)
    print_result(result, tail=20)
    if result.returncode != 0:
        raise RuntimeError("foamToVTK failed -- see output above")

    vtk_dir = os.path.join(case_dir, "VTK")
    time_dirs = sorted(
        (d for d in os.listdir(vtk_dir) if os.path.isdir(os.path.join(vtk_dir, d)) and "_" in d),
        key=lambda d: float(d.rsplit("_", 1)[1]),
    )
    if not time_dirs:
        raise RuntimeError(f"no per-time VTK output found under {vtk_dir}")
    return os.path.join(vtk_dir, time_dirs[-1], "boundary", "airfoil.vtp")


def compute_cp(case_dir, U_inf=1.0, rho=1.0, time="latestTime", export=True):
    """Returns dict with x, y, Cp arrays (one entry per surface face) for the
    airfoil patch. Cp = (p - p_inf) / (0.5*rho*U_inf^2); since OpenFOAM's
    incompressible solvers store p as kinematic pressure (p/rho) referenced
    to 0 at the outlet, Cp = p / (0.5*U_inf^2).
    """
    import pyvista as pv

    if export:
        vtp_path = export_airfoil_surface_vtk(case_dir, time)
    else:
        vtk_dir = os.path.join(case_dir, "VTK")
        time_dirs = sorted(
            (d for d in os.listdir(vtk_dir) if os.path.isdir(os.path.join(vtk_dir, d)) and "_" in d),
            key=lambda d: float(d.rsplit("_", 1)[1]),
        )
        vtp_path = os.path.join(vtk_dir, time_dirs[-1], "boundary", "airfoil.vtp")

    mesh = pv.read(vtp_path)
    p = mesh.cell_data["p"]
    centers = mesh.cell_centers().points
    x, y = centers[:, 0], centers[:, 1]
    Cp = p / (0.5 * U_inf ** 2)

    return dict(x=x, y=y, Cp=Cp)


def split_upper_lower(cp_data):
    """Splits Cp data into upper/lower surface arrays, sorted by x. Assumes
    a near-zero-camber airfoil (y=0 separates surfaces reasonably well) --
    fine for symmetric NACA sections; a cambered airfoil would need the
    camber line instead of y=0.
    """
    x, y, Cp = cp_data["x"], cp_data["y"], cp_data["Cp"]
    upper = y >= 0
    lower = ~upper
    order_u = np.argsort(x[upper])
    order_l = np.argsort(x[lower])
    return dict(
        x_upper=x[upper][order_u], Cp_upper=Cp[upper][order_u],
        x_lower=x[lower][order_l], Cp_lower=Cp[lower][order_l],
    )


def plot_cp(cp_data, title="Cp distribution", save_path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    split = split_upper_lower(cp_data)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(split["x_upper"], split["Cp_upper"], "b.-", markersize=3, label="Upper surface")
    ax.plot(split["x_lower"], split["Cp_lower"], "r.-", markersize=3, label="Lower surface")
    ax.invert_yaxis()
    ax.set_xlabel("x/c")
    ax.set_ylabel("Cp")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=140)
    return fig
