"""SPOD of the wake velocity fluctuations.

    python scripts/run_spod.py --re 100          (run after run_pod.py)

Same state vector and inner product as run_pod.py. Welch parameters: Hann
window, n_fft = 512 snapshots per block (102.4 time units, about 17 shedding
periods), 50 % overlap. Sensitivity to n_fft is reported as well.

Checks reported:
 * SPOD peak St (raw bin and sub-bin estimate) against St from Cl;
 * the Welch spectrum of Cl, sampled at the snapshot times with the same
   n_fft / window / overlap, must peak in the same bin;
 * for periodic shedding the leading SPOD mode at St_0 should lie in the
   span of POD modes 1-2, and at 2 St_0 in the span of POD modes 3-4.
"""
import argparse
import json
import os

import numpy as np
from scipy.signal import welch

from common import (DT_SNAP, INK2, ROOT, GridInterp, data_dir, fig_path,
                    load_snapshots, run_dir, save_json, style)
from analyse_forces import load_coefficients
from podspod.spod import nearest_freq_index, peak_frequency, spod

N_FFT, N_OVERLAP = 512, 256
BLUES = ["#0e3d7e", "#1757ac", "#257de0", "#519ced", "#84b9f3", "#b6d5f8"]


def main(re, N_FFT=N_FFT):
    N_OVERLAP = N_FFT // 2
    import matplotlib.pyplot as plt

    x, y, area, t, u, v, wz = load_snapshots(re)
    n_t, n_c = u.shape
    X = np.vstack([np.asarray(u, dtype=float).T, np.asarray(v, dtype=float).T])
    w = np.concatenate([area, area])
    W = np.asarray(wz, dtype=float).T
    forces = json.load(open(os.path.join(ROOT, "results", f"Re{re:g}_forces.json")))
    St_cl = forces["St_zero_crossing"]

    # ---- sensitivity of the peak to the block length
    sens = []
    for n_fft in (256, 512, 1024):
        if n_fft > n_t:
            print(f"n_fft = {n_fft} skipped: only {n_t} snapshots")
            continue
        r = spod(X, DT_SNAP, n_fft, n_overlap=n_fft // 2, weights=w)
        fb, fi = peak_frequency(r["freq"], r["eigenvalues"][:, 0])
        sens.append(dict(n_fft=n_fft, n_blocks=int(r["n_blocks"]), df=round(float(r["df"]), 6),
                         St_peak_bin=round(float(fb), 5), St_peak_interp=round(float(fi), 5)))
        print(sens[-1])

    # ---- main SPOD with modes at the fundamental and harmonics
    freq = np.fft.rfftfreq(N_FFT, DT_SNAP)
    r0 = spod(X, DT_SNAP, N_FFT, n_overlap=N_OVERLAP, weights=w)
    lam = r0["eigenvalues"]
    St_bin, St_int = peak_frequency(freq, lam[:, 0])
    i0 = nearest_freq_index(freq, St_bin)
    idx = [nearest_freq_index(freq, h * St_int) for h in (1, 2, 3)]
    res = spod(X, DT_SNAP, N_FFT, n_overlap=N_OVERLAP, weights=w, n_modes=2,
               modes_at=idx, extra=W)

    # same Welch estimate applied to Cl sampled at the snapshot times
    tc, _, cl = load_coefficients(run_dir(re))
    cl_s = np.interp(t, tc, cl)
    f_cl, P_cl = welch(cl_s - cl_s.mean(), fs=1 / DT_SNAP, window="hann", nperseg=N_FFT,
                       noverlap=N_OVERLAP, detrend=False)
    cl_bin = float(f_cl[np.argmax(P_cl[1:]) + 1])

    # SPOD vs POD subspaces
    pm = np.load(os.path.join(data_dir(re), "pod_modes.npz"))
    Phi = pm["modes"]
    def captured(psi, cols):
        c = Phi[:, cols].T @ (w * psi)
        return float(np.sum(np.abs(c) ** 2))   # psi is W-normalised, so <= 1
    cap = [captured(res["modes"][idx[0]][:, 0], [0, 1]),
           captured(res["modes"][idx[1]][:, 0], [2, 3]),
           captured(res["modes"][idx[2]][:, 0], [4, 5])]

    def frac1(i):
        return float(lam[i, 0] / lam[i].sum())

    out = dict(
        Re=re, n_snapshots=int(n_t), n_cells=int(n_c), dt_snapshot=DT_SNAP,
        n_fft=N_FFT, n_overlap=N_OVERLAP, window="hann", n_blocks=int(res["n_blocks"]),
        df=round(float(res["df"]), 6), nyquist_St=round(float(freq[-1]), 4),
        St_peak_bin=round(float(St_bin), 5), St_peak_interp=round(float(St_int), 5),
        St_from_Cl_zero_crossing=St_cl, St_from_Cl_fft=forces["St_fft"],
        Cl_welch_same_settings_peak_bin=round(cl_bin, 5),
        harmonic_bins_St=[round(float(freq[i]), 5) for i in idx],
        lambda1_share_of_total_at_harmonics=[round(frac1(i), 6) for i in idx],
        lambda1_over_lambda2_at_harmonics=[float(f"{lam[i, 0] / lam[i, 1]:.3e}") for i in idx],
        spod_energy_share_peak_bins_pm1=round(float(
            lam[i0 - 1:i0 + 2].sum() / lam.sum()), 5),
        spod_mode_in_pod_span=dict(St0_in_modes_1_2=round(cap[0], 5),
                                   St2_in_modes_3_4=round(cap[1], 5),
                                   St3_in_modes_5_6=round(cap[2], 5)),
        sensitivity=sens,
    )
    for k, val in out.items():
        print(f"{k:38s} {val}")
    save_json(f"Re{re:g}_spod.json", out)

    style()
    # ---- spectrum
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.2, 5.6), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.12))
    for j in range(lam.shape[1] - 1, -1, -1):
        a1.semilogy(freq[1:], lam[1:, j], color=BLUES[j], lw=1.6 if j == 0 else 1.1,
                    label=f"$\\lambda_{j+1}$")
    for h in (1, 2, 3, 4):
        a1.axvline(h * St_cl, color=INK2, lw=0.7, ls="--", zorder=0)
    a1.text(St_cl + 0.015, lam[i0, 0] * 1.5, f"St from $C_l$ = {St_cl:.4f}\nSPOD peak: bin {St_bin:.4f}, "
            f"interpolated {St_int:.4f}",
            fontsize=8.5, va="bottom")
    a1.set_ylim(lam[1:, -1].min() * 0.5, lam[:, 0].max() * 30)
    a1.set_ylabel(r"SPOD eigenvalue $\lambda_j$ (PSD)")
    a1.set_title(f"SPOD spectrum, Re = {re:g}  ({res['n_blocks']} blocks of {N_FFT} snapshots, "
                 f"Hann, 50 % overlap, ΔSt = {res['df']:.4f})", loc="left")
    handles, labels = a1.get_legend_handles_labels()
    a1.legend(handles[::-1], labels[::-1], fontsize=8, loc="upper left",
              bbox_to_anchor=(1.01, 1.0), handlelength=1.5, frameon=False)
    a2.plot(freq[1:], lam[1:, 0] / lam[1:].sum(axis=1), color=BLUES[0])
    a2.set_ylim(0, 1.05)
    a2.set_ylabel(r"$\lambda_1 / \sum_j \lambda_j$")
    a2.set_xlabel("St = f D / U∞")
    a2.set_xlim(0, 1.0)
    for h in (1, 2, 3, 4):
        a2.axvline(h * St_cl, color=INK2, lw=0.7, ls="--", zorder=0)
    fig.savefig(fig_path(f"Re{re:g}_spod_spectrum.png"))
    plt.close(fig)

    # ---- modes
    gi = GridInterp(x, y)
    fig, axs = plt.subplots(3, 2, figsize=(9.2, 5.8), gridspec_kw=dict(hspace=0.42, wspace=0.12))
    for r_, i in enumerate(idx):
        om = res["extra_modes"][i][:, 0]
        psi = res["modes"][i][:, 0]
        # fix the arbitrary complex phase: make the largest vorticity entry real
        ph = np.exp(-1j * np.angle(om[np.argmax(np.abs(om))]))
        om, vv = (om * ph).real, (psi[n_c:] * ph).real
        gi.show(axs[r_, 0], om / np.abs(om).max(),
                title=f"Re($\\omega_z$) of SPOD mode 1, St = {freq[i]:.4f}")
        gi.show(axs[r_, 1], vv / np.abs(vv).max(),
                title=f"Re(v) of SPOD mode 1, St = {freq[i]:.4f}")
    for ax in axs.ravel():
        ax.label_outer()
    fig.savefig(fig_path(f"Re{re:g}_spod_modes.png"))
    plt.close(fig)
    print("wrote SPOD figures")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, default=100)
    ap.add_argument("--n-fft", type=int, default=N_FFT,
                    help="block length in snapshots (default 512, 50 %% overlap)")
    a = ap.parse_args()
    main(a.re, a.n_fft)
