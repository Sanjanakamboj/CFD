"""Difference between two OpenFOAM meshes inside the PINN window (reference-error estimate).

The coarser solution is linearly interpolated onto the finer mesh's cell centres.

    python scripts/mesh_convergence.py cyl_Re40_M2 cyl_Re40_M3
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pinnflow.cylinder import load_reference  # noqa: E402
from pinnflow.physics import rel_l2, rel_l2_gauge  # noqa: E402


def main(coarse, fine):
    a = np.load(ROOT / "data" / f"{coarse}.npz")
    b = load_reference(ROOT / "data" / f"{fine}.npz")
    pts = np.column_stack([a["x"], a["y"]])
    out = {"pair": f"{coarse} interpolated onto {fine}"}
    for q in "uvp":
        f = LinearNDInterpolator(pts, a[q])(b.x, b.y)
        ok = np.isfinite(f)
        ref = getattr(b, q)[ok]
        out[f"rel_l2_{q}"] = rel_l2_gauge(f[ok], ref) if q == "p" else rel_l2(f[ok], ref)
    out["n_points"] = int(ok.sum())
    (ROOT / "results" / "mesh_convergence.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
