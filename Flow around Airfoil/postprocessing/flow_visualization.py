"""Flow visualization for an OpenFOAM airfoil case: velocity/pressure
contours, streamlines, vorticity, and eddy viscosity (nut, to see where the
turbulence model is actually active), via foamToVTK + pyvista.

Also useful for the open Cl/Cd-vs-XFOIL investigation: streamlines lifting
off the airfoil surface, or a vorticity/nut signature detached from the
wall, would be direct visual evidence of separation.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "solver"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "cfd_common"))
from docker_runner import run_in_container, print_result

import numpy as np


def export_internal_field(case_dir, time="latestTime"):
    script = f"""
foamToVTK -{time} > log.foamToVTK 2>&1
tail -20 log.foamToVTK
"""
    result = run_in_container(os.path.abspath(case_dir), script, timeout=120)
    print_result(result, tail=25)
    if result.returncode != 0:
        raise RuntimeError("foamToVTK failed -- see output above")

    vtk_dir = os.path.join(case_dir, "VTK")
    candidates = sorted(
        (d for d in os.listdir(vtk_dir) if os.path.isdir(os.path.join(vtk_dir, d)) and "_" in d),
        key=lambda d: os.path.getmtime(os.path.join(vtk_dir, d)),
    )
    return os.path.join(vtk_dir, candidates[-1], "internal.vtu")


def load_2d_slice(vtu_path, z=0.05):
    import pyvista as pv
    mesh = pv.read(vtu_path)
    return mesh.slice(normal="z", origin=(0, 0, z))


def compute_vorticity_z(slice_mesh):
    derived = slice_mesh.compute_derivative(scalars="U", vorticity=True)
    slice_mesh["vorticity_z"] = derived["vorticity"][:, 2]
    return slice_mesh


def _airfoil_outline(dat_path="../airfoils/NACA0012.dat"):
    coords = np.loadtxt(dat_path, skiprows=1)
    return coords[:, 0], coords[:, 1]


def plot_flow_field(vtu_path, xlim=(-0.5, 2.5), ylim=(-0.7, 0.7), save_prefix="flow"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyvista as pv

    sl = load_2d_slice(vtu_path)
    sl = compute_vorticity_z(sl)

    pts = sl.points
    x, y = pts[:, 0], pts[:, 1]
    U = sl.point_data["U"]
    speed = np.linalg.norm(U, axis=1)
    p = sl.point_data["p"]
    vort = sl.point_data["vorticity_z"]
    nut = sl.point_data.get("nut")

    afx, afy = _airfoil_outline()

    fields = [
        (speed, "Velocity magnitude", "viridis", None),
        (p, "Pressure", "coolwarm", None),
        (vort, "Vorticity ($\\omega_z$)", "RdBu_r", np.percentile(np.abs(vort), 98)),
    ]
    if nut is not None:
        fields.append((nut, "Eddy viscosity (nut) -- turbulence model activity", "magma", None))

    fig, axes = plt.subplots(len(fields), 1, figsize=(10, 4 * len(fields)), sharex=True, sharey=True)
    for ax, (field, title, cmap, vmax) in zip(axes, fields):
        kwargs = dict(vmin=-vmax, vmax=vmax) if vmax else {}
        tpc = ax.tripcolor(x, y, field, shading="gouraud", cmap=cmap, **kwargs)
        ax.fill(afx, afy, color="gray", zorder=5)
        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_aspect("equal")
        ax.set_title(title)
        plt.colorbar(tpc, ax=ax, fraction=0.025, pad=0.02)
    axes[-1].set_xlabel("x/c")
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_contours.png", dpi=150)
    print(f"saved {save_prefix}_contours.png")

    # streamlines seeded on a vertical line just upstream of the leading edge
    seed = pv.Line((-0.3, ylim[0], 0.05), (-0.3, ylim[1], 0.05), resolution=60)
    streamlines = sl.streamlines_from_source(
        seed, vectors="U", integration_direction="forward", max_length=10,
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    tpc = ax.tripcolor(x, y, speed, shading="gouraud", cmap="viridis")
    pts_s = streamlines.points
    for i in range(streamlines.n_cells):
        idx = streamlines.get_cell(i).point_ids
        if len(idx) > 1:
            ax.plot(pts_s[idx, 0], pts_s[idx, 1], color="white", linewidth=0.6)
    ax.fill(afx, afy, color="gray", zorder=5)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_aspect("equal")
    ax.set_title("Streamlines over velocity magnitude\n"
                  "(streamlines lifting off the surface = separation)")
    ax.set_xlabel("x/c"); ax.set_ylabel("y/c")
    plt.colorbar(tpc, ax=ax, fraction=0.025, pad=0.02)
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_streamlines.png", dpi=150)
    print(f"saved {save_prefix}_streamlines.png")


if __name__ == "__main__":
    case_dir = "../cases/NACA0012_Re1e6_AoA4"
    vtu_path = export_internal_field(case_dir)
    plot_flow_field(vtu_path, save_prefix="NACA0012_flow")
