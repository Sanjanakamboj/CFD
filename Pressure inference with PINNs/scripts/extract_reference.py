"""Extract the OpenFOAM reference fields and validation quantities into data/<case>.npz / .json.

Saved per cell (cells with x in [-3, 10], y in [-4, 4]): centre (x, y), area (2D), u, v, p.
Also saved: the first cell layer on the cylinder (for wall Cp) and global quantities
(Cd, Cl, recirculation length, separation angle, Cp at front/rear stagnation points).

Pressure is kinematic (p/rho) with p = 0 at the outlet. Cp is defined as
Cp = (p - p_ref) / (0.5 U_inf^2) with p_ref = mean pressure in the inlet column of cells (x = -15).

    python scripts/extract_reference.py openfoam/cyl_Re40_M3
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pinnflow.foam_io import latest_time_dir, read_internal_field  # noqa: E402

BOX = (-3.0, 10.0, -4.0, 4.0)
R = 0.5


def n_wall_faces(case):
    """Number of faces on the `cylinder` patch (from constant/polyMesh/boundary)."""
    txt = (Path(case) / "constant/polyMesh/boundary").read_text()
    blk = txt[txt.index("cylinder"):]
    return int(re.search(r"nFaces\s+(\d+);", blk).group(1))


def wall_layer(x, y, n_wall):
    """Indices of the first cell layer around the cylinder, sorted by angle.

    The O-grid radial lines are not exactly radial, so cells of one column do not share an
    angle. Instead, the first layer is the n_wall cells closest to the wall: with the
    expansion ratio used here every first-layer centre (r - R <= 0.75 * first cell height
    of the longest line) is closer than every second-layer centre.
    """
    r = np.hypot(x, y)
    idx = np.argsort(r)[:n_wall]
    return idx[np.argsort(np.arctan2(y[idx], x[idx]))]


def main(case):
    case = Path(case)
    tdir = latest_time_dir(case)
    C = read_internal_field(tdir / "C")
    V = read_internal_field(tdir / "V")
    U = read_internal_field(tdir / "U")
    p = read_internal_field(tdir / "p")
    x, y = C[:, 0], C[:, 1]
    area = V / 1.0  # z-thickness is 1
    re_nu = float(re.search(r"nu\s+([0-9.eE+-]+);", (case / "constant/transportProperties").read_text()).group(1))

    p_ref = float(p[x < x.min() + 0.5].mean())  # inlet column of cells

    # forces from the forceCoeffs function object (last line)
    coef = sorted(case.glob("postProcessing/forceCoeffs1/*/coefficient*.dat"))[-1]
    lines = coef.read_text().splitlines()
    head = [l for l in lines if l.startswith("#")][-1].lstrip("#").split()
    last = [l for l in lines if l and not l.startswith("#")][-1].split()
    coeffs = dict(zip(head, map(float, last)))

    # recirculation length along the centreline (u changes sign behind the cylinder)
    sel = (x > 0.3) & (x < 8) & (np.abs(y) < 0.6)
    interp = LinearNDInterpolator(np.column_stack([x[sel], y[sel]]), U[sel, 0])
    xs = np.linspace(R + 1e-3, 7.5, 7000)
    us = interp(xs, np.zeros_like(xs))
    k = np.where((us[:-1] < 0) & (us[1:] >= 0))[0][-1]
    x_reat = xs[k] - us[k] * (xs[k + 1] - xs[k]) / (us[k + 1] - us[k])

    # wall layer: tangential velocity sign change gives the separation angle (from the rear)
    w = wall_layer(x, y, n_wall_faces(case))
    th = np.arctan2(y[w], x[w])
    ut = -U[w, 0] * np.sin(th) + U[w, 1] * np.cos(th)
    up = (th > 0) & (th < np.pi / 2)
    tu, uu = th[up], ut[up]
    j = np.where(np.sign(uu[:-1]) != np.sign(uu[1:]))[0][0]
    th_sep = tu[j] - uu[j] * (tu[j + 1] - tu[j]) / (uu[j + 1] - uu[j])
    cp_w = 2.0 * (p[w] - p_ref)

    in_box = (x > BOX[0]) & (x < BOX[1]) & (y > BOX[2]) & (y < BOX[3])
    name = case.name
    np.savez_compressed(
        ROOT / "data" / f"{name}.npz",
        x=x[in_box], y=y[in_box], area=area[in_box], u=U[in_box, 0], v=U[in_box, 1], p=p[in_box],
        wall_x=x[w], wall_y=y[w], wall_p=p[w], p_ref=p_ref, nu=re_nu,
    )
    iters = int(float(tdir.name))
    fvsol = (case / "system" / "fvSolution").read_text()
    algo = "SIMPLEC" if re.search(r"consistent\s+yes", fvsol) else "SIMPLE"
    meta = {
        "case": name,
        "solver": f"OpenFOAM v2512 simpleFoam (steady, laminar, {algo}, linearUpwind/linear schemes)",
        "Re": round(1.0 / re_nu, 6),
        "n_cells": int(x.size),
        "iterations_to_convergence": iters,
        "Cd": coeffs.get("Cd"),
        "Cl": coeffs.get("Cl"),
        "recirculation_length_LD": float(x_reat - R),
        "separation_angle_deg_from_rear": float(np.degrees(th_sep)),
        "Cp_front_stagnation": float(cp_w[np.argmin(np.abs(np.abs(th) - np.pi))]),
        "Cp_rear": float(cp_w[np.argmin(np.abs(th))]),
        "first_cell_centre_dr": float(np.hypot(x[w], y[w]).mean() - R),
        "n_wall_cells": int(w.size),
        "p_ref_inlet_column": p_ref,
    }
    (ROOT / "data" / f"{name}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
