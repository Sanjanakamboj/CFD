"""Lift/drag history and Strouhal number from the lift coefficient.

    python scripts/analyse_forces.py --re 100

Cl and Cd are logged every solver step (dt = 0.005). Statistics use only the
sampling phase (t > T_TRANSIENT), the same interval as the snapshots.
St = f D / U_inf with D = U_inf = 1, estimated two independent ways:
  1. mean period between upward zero crossings of Cl (linear interpolation);
  2. peak of the Hann-windowed, zero-padded FFT of Cl, refined by a parabola
     through the log spectrum.
"""
import argparse
import glob
import os

import numpy as np

from common import DT, INK2, SERIES, T_TRANSIENT, fig_path, run_dir, save_json, style


def load_coefficients(case):
    files = glob.glob(os.path.join(case, "postProcessing", "forceCoeffs1", "*", "coefficient*.dat"))
    if not files:
        raise SystemExit("no forceCoeffs output found")
    blocks = []
    for f in files:
        start = float(os.path.basename(os.path.dirname(f)))   # run start time
        hdr = [l for l in open(f) if l.startswith("# Time")][0].lstrip("#").split()
        d = np.loadtxt(f, comments="#")
        blocks.append(np.column_stack([d[:, hdr.index("Time")], d[:, hdr.index("Cd")],
                                       d[:, hdr.index("Cl")], np.full(len(d), start)]))
    d = np.concatenate(blocks)
    # a run restarted from an earlier write overlaps the interrupted one:
    # keep, for every time, the value from the latest restart
    d = d[np.lexsort((-d[:, 3], d[:, 0]))]
    keep = np.concatenate([[True], np.diff(d[:, 0]) > 1e-9])
    return d[keep, 0], d[keep, 1], d[keep, 2]


def st_zero_crossings(t, s):
    s = s - s.mean()
    i = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    tc = t[i] - s[i] * (t[i + 1] - t[i]) / (s[i + 1] - s[i])
    periods = np.diff(tc)
    return 1.0 / periods.mean(), periods


def st_fft(t, s, pad=2 ** 22):
    s = (s - s.mean()) * np.hanning(len(s))
    F = np.abs(np.fft.rfft(s, n=pad))
    f = np.fft.rfftfreq(pad, d=t[1] - t[0])
    i = np.argmax(F[1:]) + 1
    a, b, c = np.log(F[i - 1:i + 2])
    return f[i] + 0.5 * (a - c) / (a - 2 * b + c) * (f[1] - f[0])


def main(re):
    import matplotlib.pyplot as plt
    from scipy.signal import welch

    t, cd, cl = load_coefficients(run_dir(re))
    if not np.allclose(np.diff(t), DT, atol=1e-6):
        raise SystemExit("force history is not uniformly sampled")
    s = t > T_TRANSIENT + 1e-9
    ts, cds, cls = t[s], cd[s], cl[s]
    St_zc, periods = st_zero_crossings(ts, cls)
    St_fft = st_fft(ts, cls)
    St_cd, _ = st_zero_crossings(ts, cds)          # drag oscillates at 2 St

    # drift check: lift amplitude in the first and last fifth of the window
    n5 = len(cls) // 5
    amp_first = (cls[:n5].max() - cls[:n5].min()) / 2
    amp_last = (cls[-n5:].max() - cls[-n5:].min()) / 2

    out = dict(
        Re=re, t_window=[float(ts[0]), float(ts[-1])], n_periods=int(len(periods)),
        St_zero_crossing=round(float(St_zc), 5),
        St_fft=round(float(St_fft), 5),
        period_std_over_mean=float(periods.std() / periods.mean()),
        Cd_mean=round(float(cds.mean()), 4),
        Cd_amplitude=round(float((cds.max() - cds.min()) / 2), 5),
        Cd_oscillation_frequency_over_St=round(float(St_cd / St_zc), 4),
        Cl_amplitude=round(float((cls.max() - cls.min()) / 2), 4),
        Cl_rms=round(float(cls.std()), 4),
        Cl_amplitude_first_fifth=round(float(amp_first), 4),
        Cl_amplitude_last_fifth=round(float(amp_last), 4),
    )
    for k, val in out.items():
        print(f"{k:34s} {val}")
    save_json(f"Re{re:g}_forces.json", out)

    style()
    fig = plt.figure(figsize=(8.2, 6.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.25], hspace=0.55, wspace=0.3)
    ax1, ax2 = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, :])
    for ax, y, lab in ((ax1, cl, "$C_l$"), (ax2, cd, "$C_d$")):
        ax.plot(t, y, color=SERIES[0], lw=0.6)
        ax.axvspan(ts[0], ts[-1], color="#efefef", zorder=0)
        ax.set_ylabel(lab)
        ax.set_xlim(0, t[-1])
        # the impulsive start gives a huge drag spike at t -> 0: scale the axis on t >= 10
        late = y[t >= 10.0]
        pad = 0.15 * (late.max() - late.min())
        ax.set_ylim(late.min() - pad, late.max() + pad)
    ax1.set_title(f"Re = {re:g}: force coefficients (shaded: snapshot window, "
                  f"t = {ts[0]:.0f}–{ts[-1]:.0f})", loc="left")
    ax2.set_xlabel("t U∞ / D")

    ax3 = fig.add_subplot(gs[2, 0])
    z = ts <= ts[0] + 4 / St_zc
    ax3.plot(ts[z], cls[z], color=SERIES[0], label="$C_l$")
    ax3.plot(ts[z], cds[z] - cds.mean(), color=SERIES[1], label="$C_d - \\overline{C_d}$")
    ax3.set_xlabel("t U∞ / D")
    ax3.set_title("four shedding periods", loc="left")
    ax3.set_ylim(-1.35 * abs(cls).max(), 1.75 * abs(cls).max())
    ax3.legend(loc="upper center", ncol=2, fontsize=8, frameon=False)

    ax4 = fig.add_subplot(gs[2, 1])
    f, P = welch(cls - cls.mean(), fs=1 / DT, window="hann", nperseg=min(2 ** 15, len(cls)),
                 detrend=False)
    ax4.semilogy(f, P, color=SERIES[0])
    ax4.set_xlim(0, 1.0)
    ax4.set_ylim(P.max() * 1e-9, P.max() * 5)
    ax4.set_xlabel("St = f D / U∞")
    ax4.set_ylabel("PSD of $C_l$")
    ax4.axvline(St_zc, color=INK2, lw=0.8, ls="--")
    ax4.text(St_zc + 0.02, P.max(), f"St = {St_zc:.4f}", va="top", fontsize=8.5)
    ax4.set_title("lift spectrum", loc="left")
    fig.savefig(fig_path(f"Re{re:g}_forces.png"))
    print("wrote", fig_path(f"Re{re:g}_forces.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, default=100)
    main(ap.parse_args().re)
