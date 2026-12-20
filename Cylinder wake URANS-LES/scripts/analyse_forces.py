#!/usr/bin/env python3
"""Force-coefficient statistics for one run: mean C_D, RMS C_L, Strouhal number.

Usage:
    python3 scripts/analyse_forces.py runs/urans2d --t0 100 --name urans2d
writes results/<name>_forces.json and results/<name>_forces.npz
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.dirname(__file__))
from foamio import read_dat, dat_header  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def uniform(t, y, dt=None):
    dt = dt or float(np.median(np.diff(t)))
    tu = np.arange(t[0], t[-1], dt)
    return tu, np.interp(tu, t, y), dt


def strouhal(t, cl):
    """Peak of the lift spectrum (Welch, Hann window), refined by a parabola
    through the three highest bins; also the mean period from up-crossings."""
    tu, y, dt = uniform(t, cl)
    y = y - y.mean()
    n = len(y)
    nper = min(n, max(256, int(2 ** np.floor(np.log2(n / 2)))))
    f, P = signal.welch(y, fs=1 / dt, window="hann", nperseg=nper, noverlap=nper // 2,
                        nfft=8 * nper, detrend="linear")
    k = int(np.argmax(P[1:])) + 1
    if 1 <= k < len(P) - 1:
        a, b, c = np.log(P[k - 1:k + 2])
        dk = 0.5 * (a - c) / (a - 2 * b + c)
    else:
        dk = 0.0
    f_peak = f[k] + dk * (f[1] - f[0])
    # zero up-crossings of the lift signal
    s = np.sign(y)
    up = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    t_up = tu[up] - y[up] * dt / (y[up + 1] - y[up])
    periods = np.diff(t_up)
    St_zc = 1.0 / periods.mean() if len(periods) else np.nan
    return f_peak, St_zc, len(periods), (f, P), periods


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--t0", type=float, required=True, help="start of the averaging window")
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()

    pat = os.path.join(a.case, "postProcessing/forceCoeffs1/*/coefficient.dat")
    hdr = dat_header(pat)
    d = read_dat(pat)
    t = d[:, 0]
    cd = d[:, hdr.index("Cd")]
    cl = d[:, hdr.index("Cl")]
    t1 = a.t1 if a.t1 is not None else t[-1]
    w = (t >= a.t0) & (t <= t1)
    tw, cdw, clw = t[w], cd[w], cl[w]
    # time-weighted statistics (variable time step)
    wt = np.gradient(tw)
    cd_mean = float(np.sum(cdw * wt) / wt.sum())
    cl_mean = float(np.sum(clw * wt) / wt.sum())
    cl_rms = float(np.sqrt(np.sum((clw - cl_mean) ** 2 * wt) / wt.sum()))
    cd_rms = float(np.sqrt(np.sum((cdw - cd_mean) ** 2 * wt) / wt.sum()))
    St, St_zc, nper, (f, P), periods = strouhal(tw, clw)

    out = dict(case=a.name, t_start=float(a.t0), t_end=float(t1), t_last=float(t[-1]),
               averaging_time=float(t1 - a.t0),
               n_shedding_periods=int(nper), St_spectral=float(St), St_upcrossing=float(St_zc),
               period_std=float(periods.std()) if len(periods) else None,
               Cd_mean=cd_mean, Cd_rms=cd_rms, Cl_mean=cl_mean, Cl_rms=cl_rms,
               dt_median=float(np.median(np.diff(tw))))

    # base pressure from the probe just behind the rear stagnation point,
    # relative to the area-averaged inlet pressure (both time-averaged)
    try:
        pb = read_dat(os.path.join(a.case, "postProcessing/basePressure/*/p"))
        pin = read_dat(os.path.join(a.case, "postProcessing/inletPressure/*/surfaceFieldValue.dat"))
        wb = (pb[:, 0] >= a.t0) & (pb[:, 0] <= t1)
        wi = (pin[:, 0] >= a.t0) & (pin[:, 0] <= t1)
        p_base = np.average(pb[wb, 1], weights=np.gradient(pb[wb, 0]))
        p_in = np.average(pin[wi, 1], weights=np.gradient(pin[wi, 0]))
        out["Cpb_probe"] = float(2 * (p_base - p_in))
        out["p_inlet_mean"] = float(p_in)
    except (FileNotFoundError, IndexError, ValueError) as e:
        out["Cpb_probe"] = None
        print("base pressure not available:", e)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", f"{a.name}_forces.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    np.savez_compressed(os.path.join(ROOT, "results", f"{a.name}_forces.npz"),
                        t=t, cd=cd, cl=cl, f=f, P=P, t0=a.t0, t1=t1)
    for k, v in out.items():
        print(f"{k:22s} {v}")


if __name__ == "__main__":
    main()
