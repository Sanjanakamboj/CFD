#!/usr/bin/env python3
"""Mean-flow statistics from time-averaged fields (fieldAverage output).

Reads C (cell centres), UMean, UPrime2Mean, pMean (and kMean for URANS) at one
time directory, averages over the span (cells sharing the same (x, y)), and
extracts:
  * centreline mean streamwise velocity and recirculation length L_r/D
    (distance from the cylinder base x = 0.5D to the point where <U> = 0);
  * profiles of <U>, <V>, <u'u'>, <v'v'>, <u'v'> at x/D = 1.06, 1.54, 2.02;
  * mean pressure coefficient around the cylinder and base pressure C_pb;
  * mean separation angle from the sign change of the tangential velocity
    in the first cell layer.

Usage:
    python3 scripts/analyse_fields.py runs/urans2d 300 --name urans2d
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.interpolate import LinearNDInterpolator

sys.path.insert(0, os.path.dirname(__file__))
from foamio import read_field  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STATIONS = (1.06, 1.54, 2.02)


def span_average(xy, *arrays, tol=1e-5):
    """Average over cells whose (x, y) centres coincide to within `tol`.

    Centres of the same extruded column can differ by round-off (~1e-7), so a
    plain rounding key may split a column at a rounding boundary. Points are
    rounded first, then representatives closer than `tol` are merged
    (union-find over KD-tree pairs). Distinct cell centres in these meshes are
    >= ~1e-3 D apart, so tol = 1e-5 D cannot merge different columns.
    """
    from scipy.spatial import cKDTree

    key = np.round(xy, int(np.ceil(-np.log10(tol))) + 1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    parent = np.arange(len(uniq))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in cKDTree(uniq).query_pairs(r=tol, output_type="ndarray"):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(len(uniq))])
    _, group = np.unique(roots, return_inverse=True)
    inv = group.ravel()[inv]
    ng = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=ng)

    def gmean(arr):
        arr2 = arr.reshape(len(arr), -1)
        s = np.zeros((ng, arr2.shape[1]))
        for c in range(arr2.shape[1]):
            s[:, c] = np.bincount(inv, weights=arr2[:, c], minlength=ng)
        s /= cnt[:, None]
        return s if arr.ndim > 1 else s[:, 0]

    return gmean(xy), cnt, [gmean(arr) for arr in arrays]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("time")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    tdir = os.path.join(a.case, a.time)

    C = read_field(os.path.join(tdir, "C"))
    U = read_field(os.path.join(tdir, "UMean"))
    R = read_field(os.path.join(tdir, "UPrime2Mean"))
    P = read_field(os.path.join(tdir, "pMean"))
    kfile = os.path.join(tdir, "kMean")
    K = read_field(kfile) if os.path.exists(kfile) else None

    xyz = C["internal"]
    n = len(xyz)
    arrays = [U["internal"], R["internal"], P["internal"]]
    if K is not None:
        arrays.append(K["internal"])
    xy, cnt, avg = span_average(xyz[:, :2], *arrays)
    Um, Rm, pm = avg[0], avg[1], avg[2]
    km = avg[3] if K is not None else np.zeros(len(xy))
    print(f"{n} cells -> {len(xy)} spanwise-averaged points ({cnt.min()}-{cnt.max()} cells each)")

    # reference pressure: area-weighted mean of pMean on the inlet patch
    p_in_patch = P["patches"]["inlet"]
    p_ref = float(np.mean(p_in_patch)) if p_in_patch is not None and np.size(p_in_patch) > 1 else 0.0

    # columns: U V W  uu uv uw vv vw ww  p  k
    data = np.column_stack([Um, Rm, pm, km])
    interp = LinearNDInterpolator(xy, data)

    # centreline
    xc = np.linspace(0.5005, 10.0, 2000)
    cl = interp(np.column_stack([xc, np.zeros_like(xc)]))
    uc = cl[:, 0]
    # recirculation length: last downstream zero crossing of <U> on y = 0
    neg = np.where(uc < 0)[0]
    Lr = None
    if len(neg):
        i = neg[-1]
        if i + 1 < len(uc):
            x0 = xc[i] - uc[i] * (xc[i + 1] - xc[i]) / (uc[i + 1] - uc[i])
            Lr = float(x0 - 0.5)
    i_min = int(np.nanargmin(uc))

    # profiles at the three stations
    yy = np.linspace(-3, 3, 601)
    prof = {}
    for xs in STATIONS:
        v = interp(np.column_stack([np.full_like(yy, xs), yy]))
        prof[xs] = v

    # pressure coefficient around the cylinder (patch values, span-averaged)
    cf = C["patches"]["cylinder"]
    pc = P["patches"]["cylinder"]
    th = np.degrees(np.arctan2(cf[:, 1], cf[:, 0]))          # 0 = rear, 180 = front
    phi = 180.0 - np.abs(th)                                   # angle from front stagnation
    key = np.round(phi, 4)
    uphi, inv = np.unique(key, return_inverse=True)
    cp = 2.0 * (np.bincount(inv.ravel(), weights=pc) / np.bincount(inv.ravel()) - p_ref)
    Cpb = float(cp[np.argmax(uphi)])                           # closest to phi = 180
    Cp_front = float(cp[np.argmin(uphi)])

    # separation angle from first-layer tangential velocity
    r = np.hypot(xy[:, 0], xy[:, 1])
    first = r < r.min() + 1e-6
    th1 = np.arctan2(xy[first, 1], xy[first, 0])
    ut = -Um[first, 0] * np.sin(th1) + Um[first, 1] * np.cos(th1)
    phi1 = 180.0 - np.degrees(np.abs(th1))
    seps = []
    for side in (1, -1):                                       # upper, lower surface
        sel = np.sign(th1) == side
        o = np.argsort(phi1[sel])
        p_s, u_s = phi1[sel][o], ut[sel][o] * (-side)          # >0 when attached
        bad = np.where(u_s < 0)[0]
        if len(bad):
            j = bad[0]
            seps.append(float(p_s[j - 1] + (p_s[j] - p_s[j - 1]) * u_s[j - 1] / (u_s[j - 1] - u_s[j])))
    theta_sep = float(np.mean(seps)) if seps else None

    # peak Reynolds stresses in the near wake (resolved part; for URANS the
    # isotropic modelled part 2k/3 is added to the normal stresses)
    win = (xy[:, 0] > 0.5) & (xy[:, 0] < 4.0) & (np.abs(xy[:, 1]) < 1.5)
    uu = Rm[:, 0] + 2.0 / 3.0 * km
    vv = Rm[:, 3] + 2.0 / 3.0 * km
    uv = Rm[:, 1]
    peaks = {}
    for nm, arr, fn in (("uu_max", uu, np.argmax), ("vv_max", vv, np.argmax), ("uv_min", uv, np.argmin)):
        sel = np.where(win & ((xy[:, 1] > 0) if nm == "uv_min" else True))[0]
        j = sel[fn(arr[sel])]
        peaks[nm] = dict(value=float(arr[j]), x=float(xy[j, 0]), y=float(xy[j, 1]))

    res = dict(case=a.name, time=a.time, n_cells=n, n_points_2d=int(len(xy)), p_ref_inlet=p_ref,
               Lr_over_D=Lr, U_centreline_min=float(np.nanmin(uc)), x_at_Umin=float(xc[i_min]),
               Cpb=Cpb, Cp_front_stagnation=Cp_front, theta_sep_deg=theta_sep,
               theta_sep_upper_lower=seps, peak_stresses=peaks,
               modelled_k_included=bool(K is not None))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", f"{a.name}_fields.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    np.savez_compressed(os.path.join(ROOT, "results", f"{a.name}_fields.npz"),
                        xc=xc, centreline=cl, y=yy,
                        **{f"profile_{xs:.2f}": prof[xs] for xs in STATIONS},
                        phi=uphi, cp=cp,
                        columns=np.array("U V W uu uv uw vv vw ww p k".split()))
    for k, v in res.items():
        print(f"{k:22s} {v}")


if __name__ == "__main__":
    main()
