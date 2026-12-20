#!/usr/bin/env python3
"""Add a 3D random perturbation to an ASCII OpenFOAM velocity field (in place).

Used to seed the LES from the mapped (spanwise-uniform) 2D URANS solution:
without a 3D perturbation the flow would stay two-dimensional for a long time.
(setExprFields in v2512 aborts when an expression references an existing
field, hence this small script.)

    u' = amp * exp(-0.1 y^2) * (r_x, r_y + 0.5 sin(2 pi z / Lz), r_z + 0.5 cos(4 pi z / Lz)),
    r ~ U(-0.5, 0.5), fixed seed.

Usage: python3 scripts/add_noise.py <case>/0 --amp 0.1 --Lz 3.14159
"""
import argparse
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from foamio import read_field  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("timedir")
    ap.add_argument("--amp", type=float, default=0.1)
    ap.add_argument("--Lz", type=float, default=np.pi)
    ap.add_argument("--seed", type=int, default=3900)
    a = ap.parse_args()

    upath = os.path.join(a.timedir, "U")
    txt = open(upath).read()
    if re.search(r"format\s+binary", txt[:2000]):
        sys.exit("U must be ASCII (set writeFormat ascii before mapFields)")
    U = read_field(upath)["internal"]
    C = read_field(os.path.join(a.timedir, "C"))["internal"]
    if U.ndim == 1:                     # uniform field
        U = np.tile(U, (len(C), 1))
    rng = np.random.default_rng(a.seed)
    r = rng.uniform(-0.5, 0.5, size=(len(C), 3))
    env = a.amp * np.exp(-0.1 * C[:, 1] ** 2)
    k = 2 * np.pi / a.Lz
    du = np.column_stack([r[:, 0], r[:, 1] + 0.5 * np.sin(k * C[:, 2]),
                          r[:, 2] + 0.5 * np.cos(2 * k * C[:, 2])]) * env[:, None]
    Un = U + du

    i0 = txt.index("internalField")
    i1 = txt.index("boundaryField")
    body = "\n".join(f"({u:.8g} {v:.8g} {w:.8g})" for u, v, w in Un)
    new = (txt[:i0] + f"internalField   nonuniform List<vector> \n{len(Un)}\n(\n{body}\n)\n;\n\n"
           + txt[i1:])
    with open(upath, "w") as fh:
        fh.write(new)
    print(f"added noise to {len(Un)} cells: rms(u')={np.sqrt((du**2).mean(axis=0))}")


if __name__ == "__main__":
    main()
