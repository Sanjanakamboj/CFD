"""Read the OpenFOAM snapshots of the sampling phase and store the wake window.

    python scripts/extract_snapshots.py --re 100

Writes data/Re100/{grid.npz, t.npy, u.npy, v.npy, wz.npy}; u, v, wz are
float32 arrays of shape (n_snapshots, n_window_cells). grid.npz holds the
cell-centre coordinates and cell areas (cell volume / dz), which are the
quadrature weights of the POD/SPOD inner product.
"""
import argparse
import os

import numpy as np

from common import DT_SNAP, DZ, ROOT, T_TRANSIENT, WINDOW, data_dir, run_dir
from podspod.foam_io import read_internal_field


def time_dirs(case):
    out = []
    for name in os.listdir(case):
        try:
            t = float(name)
        except ValueError:
            continue
        if t > T_TRANSIENT + 1e-9 and os.path.isfile(os.path.join(case, name, "U")):
            out.append((t, name))
    return sorted(out)


def main(re, t_max=None):
    case = run_dir(re)
    C = read_internal_field(os.path.join(case, "0", "C"))
    V = read_internal_field(os.path.join(case, "0", "V"))
    x, y = C[:, 0], C[:, 1]
    m = (x >= WINDOW["xmin"]) & (x <= WINDOW["xmax"]) & (np.abs(y) <= WINDOW["ymax"])
    idx = np.where(m)[0]
    print(f"{m.sum()} of {len(x)} cells in window {WINDOW}")

    times = time_dirs(case)
    if t_max is not None:
        times = [(tt, name) for tt, name in times if tt <= t_max + 1e-9]
    t = np.array([tt for tt, _ in times])
    steps = np.diff(t)
    if not np.allclose(steps, DT_SNAP, atol=1e-6):
        raise SystemExit(f"snapshot spacing not uniform: min {steps.min()}, max {steps.max()}")
    n = len(times)
    print(f"{n} snapshots, t = {t[0]:.2f} .. {t[-1]:.2f}, dt = {DT_SNAP}")

    d = data_dir(re)
    u = np.lib.format.open_memmap(os.path.join(d, "u.npy"), "w+", np.float32, (n, len(idx)))
    v = np.lib.format.open_memmap(os.path.join(d, "v.npy"), "w+", np.float32, (n, len(idx)))
    wz = np.lib.format.open_memmap(os.path.join(d, "wz.npy"), "w+", np.float32, (n, len(idx)))
    U_sum = np.zeros((len(x), 3))
    p_sum = np.zeros(len(x))
    for k, (_, name) in enumerate(times):
        U = read_internal_field(os.path.join(case, name, "U"))
        W = read_internal_field(os.path.join(case, name, "vorticity"))
        u[k], v[k], wz[k] = U[idx, 0], U[idx, 1], W[idx, 2]
        U_sum += U
        p_sum += read_internal_field(os.path.join(case, name, "p"))
        if k % 250 == 0:
            print(f"  {k}/{n}  t = {t[k]:.2f}  max|wz| = {np.abs(W[idx, 2]).max():.2f}")
    for a in (u, v, wz):
        a.flush()
    np.save(os.path.join(d, "t.npy"), t)
    np.savez(os.path.join(d, "grid.npz"), x=x[idx], y=y[idx], area=V[idx] / DZ, cells=idx)
    print("wrote", d)
    if t_max is not None:
        print("--t-max given: partial set, time-averaged full-mesh field not written")
        return

    # time-averaged field on the whole mesh (same snapshots), e.g. for a
    # mean-flow stability / resolvent analysis
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", f"mean_field_Re{re:g}.npz")
    np.savez_compressed(
        out, x=x, y=y, area=V / DZ, Ux=U_sum[:, 0] / n, Uy=U_sum[:, 1] / n, p=p_sum / n,
        Re=re, nu=1.0 / re, t_first=t[0], t_last=t[-1], n_snapshots=n,
        note="OpenFOAM cell centres (z = 0.05) of the 45,484-cell mesh in runs/mesh; "
             "area = cell volume / dz; p is kinematic pressure; mean over the snapshots "
             "of the sampling phase")
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, default=100)
    ap.add_argument("--t-max", type=float, default=None,
                    help="use only snapshots up to this time (to test the chain while the "
                         "solver is still running); the mean-field file is then not written")
    a = ap.parse_args()
    main(a.re, a.t_max)
