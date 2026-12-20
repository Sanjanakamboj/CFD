"""Figures for the Burgers warm-up from results/burgers_seed*.{json,csv,npy}.

    python scripts/plot_burgers.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pinnflow import plotstyle as ps  # noqa: E402
from pinnflow.burgers_ref import cole_hopf_grid, raissi_grid  # noqa: E402

plt = ps.plt
RES, FIG = ROOT / "results", ROOT / "figures"


def load_runs():
    runs = []
    for j in sorted(RES.glob("burgers_seed*.json")):
        m = json.loads(j.read_text())
        h = np.genfromtxt(RES / f"burgers_seed{m['seed']}_history.csv", delimiter=",", names=True, dtype=None,
                          encoding=None)
        pred = np.load(RES / f"burgers_seed{m['seed']}_pred.npy")
        runs.append((m, h, pred))
    return runs


def main():
    ps.apply()
    FIG.mkdir(exist_ok=True)
    runs = load_runs()
    x, t = raissi_grid()
    u_ref = cole_hopf_grid(x, t)
    errs = np.array([m["rel_l2_u"] for m, _, _ in runs])
    med = int(np.argsort(errs)[len(errs) // 2])
    m, _, pred = runs[med]

    # --- solution figure (median seed) ---
    fig = plt.figure(figsize=(11.5, 5.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1], hspace=0.45, wspace=0.42)
    ext = [t[0], t[-1], x[0], x[-1]]
    panels = [(u_ref, "Reference u(t, x) (Cole-Hopf, exact)", ps.DIV, (-1, 1)),
              (pred, f"PINN u(t, x) (seed {m['seed']})", ps.DIV, (-1, 1)),
              (np.abs(pred - u_ref), "|PINN - reference|", ps.SEQ, (0, None))]
    for k, (f, title, cmap, (lo, hi)) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        im = ax.imshow(f.T, origin="lower", extent=ext, aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
        ax.grid(False)
        ax.set_title(title, loc="left")
        ax.set_xlabel("t")
        ax.set_ylabel("x")
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    for k, tk in enumerate([0.25, 0.50, 0.75]):
        i = int(np.argmin(np.abs(t - tk)))
        ax = fig.add_subplot(gs[1, k])
        ax.plot(x, u_ref[i], color=ps.REF_COLOR, lw=2.2, label="reference")
        ax.plot(x, pred[i], color=ps.SERIES[0], lw=1.6, ls="--", label="PINN")
        ax.set_title(f"t = {t[i]:.2f}", loc="left")
        ax.set_xlabel("x")
        ax.set_ylim(-1.1, 1.1)
        if k == 0:
            ax.set_ylabel("u")
            ax.legend(loc="upper right")
    fig.suptitle(f"Burgers, nu = 0.01/pi: PINN vs exact solution (relative L2 error {m['rel_l2_u']:.2e}, "
                 f"median of {len(runs)} seeds)", x=0.06, ha="left", fontsize=10.5)
    fig.savefig(FIG / "burgers_solution.png")
    plt.close(fig)

    # --- convergence figure (all seeds) ---
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, (m, h, _) in enumerate(runs):
        c = ps.SERIES[k]
        lab = f"seed {m['seed']}"
        axs[0].semilogy(h["iteration"], h["mse_u"] + h["mse_f"], color=c, label=lab)
        axs[1].semilogy(h["iteration"], h["rel_l2"], color=c, label=lab)
    for ax in axs:
        ax.axvline(runs[0][0]["adam_iters"], color=ps.TEXT2, lw=0.8, ls=":")
        ax.set_xlabel("iteration")
    axs[0].text(runs[0][0]["adam_iters"], axs[0].get_ylim()[1], " Adam | L-BFGS", va="top", fontsize=8, color=ps.TEXT2)
    axs[0].set_title("Training loss (data + PDE residual)", loc="left")
    axs[1].set_title("Relative L2 error vs exact solution (256 x 100 grid)", loc="left")
    axs[1].legend(loc="lower left")
    worst = int(np.argmax(errs))
    hw = runs[worst][1]
    ratio = errs[worst] / np.median(errs)
    if ratio > 5:
        axs[1].annotate(f"seed {runs[worst][0]['seed']}: similar final loss,\n"
                        f"but {ratio:.0f}x the median error",
                        xy=(hw["iteration"][-1], hw["rel_l2"][-1]), xytext=(2600, 0.25), fontsize=7.5,
                        color=ps.TEXT2, arrowprops=dict(arrowstyle="-", color=ps.TEXT2, lw=0.6))
    fig.savefig(FIG / "burgers_convergence.png")
    plt.close(fig)
    print("seeds:", [m["seed"] for m, _, _ in runs], "rel L2:", errs)


if __name__ == "__main__":
    main()
