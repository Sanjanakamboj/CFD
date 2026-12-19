"""Snapshot POD of the wake velocity fluctuations.

    python scripts/run_pod.py --re 100

State vector q = (u', v') on the window cells, inner product
(q1, q2) = sum_cells area * (u1 u2 + v1 v2), i.e. twice the fluctuating
kinetic energy integrated over the window. The vorticity of each mode is
obtained by projecting the vorticity snapshots on the POD temporal
coefficients, omega_k = <a_k omega'> / lambda_k, which equals the curl of the
velocity mode because the curl is linear.
"""
import argparse
import os

import numpy as np

from common import (DT_SNAP, SERIES, GridInterp, data_dir, fig_path, load_snapshots,
                    save_json, style)
from analyse_forces import st_zero_crossings
from podspod.pod import pod, reconstruction_error


def main(re, n_show=6):
    import matplotlib.pyplot as plt

    x, y, area, t, u, v, wz = load_snapshots(re)
    n_t, n_c = u.shape
    X = np.vstack([np.asarray(u, dtype=float).T, np.asarray(v, dtype=float).T])
    w = np.concatenate([area, area])
    print(f"snapshot matrix {X.shape}, {n_t} snapshots, dt = {DT_SNAP}")

    res = pod(X, weights=w, method="snapshots", n_modes=60)
    lam, A, E = res["eigenvalues"], res["coefficients"], res["total_energy"]
    frac = lam / E
    cum = np.cumsum(frac)
    ranks = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30]
    err = reconstruction_error(X, res, ranks, weights=w)
    err_from_lam = np.sqrt(np.clip(1 - cum[np.array(ranks) - 1], 0, None))

    # check: orthonormality of the computed modes, and energy bookkeeping
    G = res["modes"][:, :20].T @ (w[:, None] * res["modes"][:, :20])
    orth_err = float(np.abs(G - np.eye(20)).max())

    # frequencies of the temporal coefficients (shedding = mode pair 1-2)
    St_a = [float(st_zero_crossings(t, A[:, k])[0]) for k in range(6)]

    # vorticity of the modes by projection of the vorticity snapshots
    W = np.asarray(wz, dtype=float)
    Wm = W.mean(axis=0)
    om = ((W - Wm).T @ A[:, :n_show]) / (n_t * lam[:n_show])

    out = dict(
        Re=re, n_snapshots=int(n_t), n_cells=int(n_c), dt_snapshot=DT_SNAP,
        t_window=[float(t[0]), float(t[-1])],
        energy_fraction_modes_1_10=[round(float(a), 6) for a in frac[:10]],
        energy_fraction_pair_1_2=round(float(frac[0] + frac[1]), 5),
        energy_fraction_pair_3_4=round(float(frac[2] + frac[3]), 5),
        energy_fraction_pair_5_6=round(float(frac[4] + frac[5]), 5),
        cumulative_energy_modes_1_10=[round(float(a), 6) for a in cum[:10]],
        reconstruction_ranks=ranks,
        reconstruction_error_explicit=[float(f"{e:.4e}") for e in err],
        reconstruction_error_from_eigenvalues=[float(f"{e:.4e}") for e in err_from_lam],
        max_abs_orthonormality_error_modes_1_20=orth_err,
        St_of_temporal_coefficients_1_6=[round(s, 4) for s in St_a],
    )
    for k, val in out.items():
        print(f"{k:42s} {val}")
    save_json(f"Re{re:g}_pod.json", out)

    style()
    # ---- energy spectrum and reconstruction error
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.2, 3.2), gridspec_kw=dict(wspace=0.32))
    k = np.arange(1, 31)
    a1.semilogy(k, 100 * frac[:30], "o", ms=4, color=SERIES[0])
    a1.set_xlabel("mode k")
    a1.set_ylabel(r"energy fraction $\lambda_k / \sum\lambda$  (%)")
    a1.set_title(f"POD energy, Re = {re:g}", loc="left")
    a1.text(0.97, 0.97, "\n".join(f"modes {j+1}–{j+2}: {100*(frac[j]+frac[j+1]):.2f} %"
                                   for j in (0, 2, 4)),
            transform=a1.transAxes, ha="right", va="top", fontsize=8.5, linespacing=1.5)
    a2.semilogy(ranks, err, "o", ms=5, color=SERIES[0], label="explicit reconstruction")
    a2.semilogy(np.arange(1, 31), np.sqrt(np.clip(1 - cum[:30], 1e-30, None)), "-", lw=1,
                color=SERIES[1], label=r"$\sqrt{1 - \sum_{k\leq r}\lambda_k / \sum\lambda}$")
    a2.set_xlabel("number of modes r")
    a2.set_ylabel(r"relative error  $\|q' - q'_r\|_W \,/\, \|q'\|_W$")
    a2.set_title("rank-r reconstruction error", loc="left")
    a2.legend(fontsize=8)
    fig.savefig(fig_path(f"Re{re:g}_pod_energy.png"))
    plt.close(fig)

    # ---- mean, snapshot and mode vorticity
    gi = GridInterp(x, y)
    fig, axs = plt.subplots(4, 2, figsize=(9.2, 7.6), gridspec_kw=dict(hspace=0.45, wspace=0.12))
    gi.show(axs[0, 0], Wm, vmax=3.0, title=r"mean vorticity $\overline{\omega_z}$")
    gi.show(axs[0, 1], W[-1], vmax=3.0, title=f"snapshot vorticity, t = {t[-1]:.1f}")
    for j in range(n_show):
        ax = axs[1 + j // 2, j % 2]
        gi.show(ax, om[:, j] / np.abs(om[:, j]).max(),
                title=f"POD mode {j+1} vorticity ({100*frac[j]:.2f} %)")
    for ax in axs.ravel():
        ax.label_outer()
    fig.savefig(fig_path(f"Re{re:g}_pod_modes.png"))
    plt.close(fig)

    # ---- temporal coefficients and phase portraits
    fig = plt.figure(figsize=(8.2, 5.4))
    gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.42)
    ax = fig.add_subplot(gs[0, :])
    z = t <= t[0] + 4 / St_a[0]
    for j in range(4):
        ax.plot(t[z], A[z, j] / np.sqrt(2 * lam[j]), color=(SERIES + ["#f2a600"])[j], label=f"$a_{j+1}$")
    ax.set_xlabel("t U∞ / D")
    ax.set_ylabel(r"$a_k / \sqrt{2\lambda_k}$")
    ax.set_title("POD temporal coefficients (four shedding periods)", loc="left")
    ax.legend(ncol=4, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 1.0))
    pairs = [(0, 1, "$a_1$", "$a_2$"), (0, 2, "$a_1$", "$a_3$"), (2, 3, "$a_3$", "$a_4$")]
    for c, (i, j, li, lj) in enumerate(pairs):
        ax = fig.add_subplot(gs[1, c])
        ax.plot(A[:, i], A[:, j], ".", ms=1.5, color=SERIES[0])
        ax.set_xlabel(li)
        ax.set_ylabel(lj)
        ax.set_title(f"{li} vs {lj}", loc="left")
        ax.ticklabel_format(style="sci", scilimits=(-2, 2))
    fig.savefig(fig_path(f"Re{re:g}_pod_coefficients.png"))
    plt.close(fig)
    print("wrote POD figures")
    np.savez_compressed(os.path.join(data_dir(re), "pod_modes.npz"), modes=res["modes"][:, :n_show],
                        vorticity=om, eigenvalues=lam, coefficients=A[:, :10], t=t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, default=100)
    main(ap.parse_args().re)
