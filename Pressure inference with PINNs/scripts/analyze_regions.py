"""Where are the PINN-OpenFOAM differences? Split the error by mesh region.

The O-grid has block interfaces on the diagonals |x| = |y| (inside the square [-2, 2]^2)
and on the lines x = +-2, y = +-2. The OpenFOAM solution changes most between meshes
exactly there (see results/mesh_convergence.json), so differences on these lines are
partly reference (discretisation) error rather than PINN error. This script reports, for
every run with saved fields:
  * relative L2 pressure error over the whole window and with 0.1 D-wide bands around the
    block interfaces excluded;
  * the same split for the reference itself (M2 vs M3) as a yardstick;
  * wall Cp errors with +-5 deg around the O-grid block corners (45 and 135 deg from the
    front stagnation point) excluded.

    python scripts/analyze_regions.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pinnflow.cylinder import load_reference, wall_angle_deg  # noqa: E402
from pinnflow.physics import rel_l2_gauge  # noqa: E402

BAND = 0.05  # half-width of the excluded band (D)


def interface_mask(x, y):
    diag = (np.abs(np.abs(x) - np.abs(y)) < BAND) & (np.abs(x) < 2 + BAND) & (np.abs(y) < 2 + BAND)
    lines = (np.abs(np.abs(x) - 2) < BAND) | (np.abs(np.abs(y) - 2) < BAND)
    return diag | lines


def corner_mask_wall(x, y):
    th = wall_angle_deg(x, y)
    return (np.abs(th - 45) < 5) | (np.abs(th - 135) < 5)


def main():
    ref = load_reference(ROOT / "data" / "cyl_Re40_M3.npz")
    on = interface_mask(ref.x, ref.y)
    out = {"band_half_width_D": BAND, "fraction_of_cells_in_bands": float(on.mean())}
    m2 = np.load(ROOT / "data" / "cyl_Re40_M2.npz")
    p2 = LinearNDInterpolator(np.column_stack([m2["x"], m2["y"]]), m2["p"])(ref.x, ref.y)
    out["reference_M2_vs_M3_rel_l2_p"] = {"all": rel_l2_gauge(p2, ref.p), "outside_bands": rel_l2_gauge(p2[~on], ref.p[~on])}
    wc = corner_mask_wall(ref.wall_x, ref.wall_y)
    runs = {}
    for f in sorted((ROOT / "results" / "cylinder").glob("*_fields.npz")):
        tag = f.name.replace("_fields.npz", "")
        z = np.load(f)
        dcp = z["wall_cp_pinn"] - z["wall_cp_ref"]
        runs[tag] = {
            "rel_l2_p_all": rel_l2_gauge(z["p"], ref.p),
            "rel_l2_p_outside_bands": rel_l2_gauge(z["p"][~on], ref.p[~on]),
            "wall_cp_max_abs_err_all": float(np.abs(dcp).max()),
            "wall_cp_max_abs_err_excl_corners": float(np.abs(dcp[~wc]).max()),
            "wall_cp_rms_err_excl_corners": float(np.sqrt(np.mean(dcp[~wc] ** 2))),
        }
    out["runs"] = runs
    (ROOT / "results" / "region_errors.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
