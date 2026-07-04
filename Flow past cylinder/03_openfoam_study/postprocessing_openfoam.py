"""Flow visualization for an OpenFOAM cylinder case: velocity/pressure
contours, streamlines, and vorticity (the von Karman vortex street), via
foamToVTK + pyvista.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "cfd_common"))
from docker_runner import run_in_container, print_result

import numpy as np


def export_internal_field(case_dir, time):
    """Runs foamToVTK for the internal (volume) field at a given time.
    Returns the path to the resulting .vtu file."""
    script = f"""
foamToVTK -time {time} > log.foamToVTK_{time} 2>&1
tail -15 log.foamToVTK_{time}
"""
    result = run_in_container(os.path.abspath(case_dir), script, timeout=120)
    print_result(result, tail=20)
    if result.returncode != 0:
        raise RuntimeError("foamToVTK failed -- see output above")

    # foamToVTK names the output folder by *timestep index*, not the time
    # value itself (e.g. t=80 with dt=0.005 -> folder "work_16000") -- just
    # take the most recently modified folder, simplest and robust.
    vtk_dir = os.path.join(case_dir, "VTK")
    candidates = sorted(
        (d for d in os.listdir(vtk_dir) if os.path.isdir(os.path.join(vtk_dir, d)) and "_" in d),
        key=lambda d: os.path.getmtime(os.path.join(vtk_dir, d)),
    )
    return os.path.join(vtk_dir, candidates[-1], "internal.vtu")


def load_2d_slice(vtu_path, z=0.05):
    """Loads the internal field and slices at mid-z to get a clean 2D plane
    (the mesh is a single cell thick in z, so this just picks the mid-plane).
    """
    import pyvista as pv
    mesh = pv.read(vtu_path)
    return mesh.slice(normal="z", origin=(0, 0, z))


def compute_vorticity_z(slice_mesh):
    """Computes the z-component of vorticity (curl of U) -- the only
    nonzero component for a 2D planar flow, omega_z = dv/dx - du/dy."""
    derived = slice_mesh.compute_derivative(scalars="U", vorticity=True)
    slice_mesh["vorticity_z"] = derived["vorticity"][:, 2]
    return slice_mesh


def plot_flow_field(vtu_path, xlim=(-2, 15), ylim=(-3, 3), save_prefix="flow"):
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

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True, sharey=True)

    for ax, field, title, cmap in [
        (axes[0], speed, "Velocity magnitude", "viridis"),
        (axes[1], p, "Pressure", "coolwarm"),
        (axes[2], vort, "Vorticity ($\\omega_z$) -- von Karman vortex street", "RdBu_r"),
    ]:
        vmax = np.percentile(np.abs(field), 98) if title.startswith("Vort") else None
        kwargs = dict(vmin=-vmax, vmax=vmax) if vmax else {}
        tpc = ax.tripcolor(x, y, field, shading="gouraud", cmap=cmap, **kwargs)
        ax.add_patch(plt.Circle((0, 0), 0.5, color="gray", zorder=5))
        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_aspect("equal")
        ax.set_title(title)
        plt.colorbar(tpc, ax=ax, fraction=0.025, pad=0.02)

    axes[-1].set_xlabel("x/D")
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_contours.png", dpi=150)
    print(f"saved {save_prefix}_contours.png")

    # streamlines (via pyvista's 2D streamline tracer, seeded on a vertical line upstream)
    seed = pv.Line((-1.5, ylim[0], 0.05), (-1.5, ylim[1], 0.05), resolution=40)
    streamlines = sl.streamlines_from_source(
        seed, vectors="U", integration_direction="forward", max_length=30,
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    tpc = ax.tripcolor(x, y, speed, shading="gouraud", cmap="viridis")
    pts_s = streamlines.points
    for i in range(streamlines.n_cells):
        cell = streamlines.get_cell(i)
        idx = cell.point_ids
        if len(idx) > 1:
            ax.plot(pts_s[idx, 0], pts_s[idx, 1], color="white", linewidth=0.6)
    ax.add_patch(plt.Circle((0, 0), 0.5, color="gray", zorder=5))
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_aspect("equal")
    ax.set_title("Streamlines over velocity magnitude")
    ax.set_xlabel("x/D"); ax.set_ylabel("y/D")
    plt.colorbar(tpc, ax=ax, fraction=0.025, pad=0.02)
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_streamlines.png", dpi=150)
    print(f"saved {save_prefix}_streamlines.png")


if __name__ == "__main__":
    case_dir = "cases/Re100_icoFoam"
    vtu_path = export_internal_field(case_dir, time=80)
    plot_flow_field(vtu_path, save_prefix="Re100_flow")
